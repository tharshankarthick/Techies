// HydraQ desktop launcher: unpacks the bundled runtime once, starts the local Streamlit server,
// opens it in an Edge/Chrome app window and stops the server when that window closes.
// Build: desktop\build_desktop.py (compiled with the .NET Framework csc.exe that ships with Windows).
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

static class HydraQLauncher
{
    static string Here { get { return AppDomain.CurrentDomain.BaseDirectory; } }

    [STAThread]
    static int Main()
    {
        Application.EnableVisualStyles();
        Form splash = null;
        Process server = null;
        try
        {
            string buildId = File.ReadAllText(Path.Combine(Here, "build_id.txt")).Trim();
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HydraQ", buildId);
            string appDir = Path.Combine(root, "HydraQ");
            string marker = Path.Combine(root, ".ready");

            splash = Splash("Starting HydraQ…");
            if (!File.Exists(marker))
            {
                SetText(splash, "First start: unpacking HydraQ (about a minute)…");
                if (Directory.Exists(root)) Directory.Delete(root, true);   // remove a half-finished unpack
                Directory.CreateDirectory(root);
                string tar = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), "tar.exe");
                string payload = Path.Combine(Here, "payload.tar.xz");
                if (!File.Exists(payload))   // the payload ships split into parts (each under GitHub's upload limit)
                {
                    payload = Path.Combine(root, "payload.tar.xz");
                    using (var outStream = File.Create(payload))
                        for (int i = 1; File.Exists(Path.Combine(Here, "payload.tar.xz." + i.ToString("000"))); i++)
                            using (var part = File.OpenRead(Path.Combine(Here, "payload.tar.xz." + i.ToString("000"))))
                                part.CopyTo(outStream);
                }
                Run(tar, "-xf \"" + payload + "\" -C \"" + root + "\"", 600000);
                if (payload.StartsWith(root)) File.Delete(payload);
                // Compile every module once now (the bundle ships sources only to stay small); otherwise the first
                // page load compiles hundreds of modules while antivirus scans each new file.
                SetText(splash, "First start: optimising the bundled Python modules (a few minutes, only once)…");
                Run(Path.Combine(appDir, "runtime", "python.exe"), "-m compileall -q -j 0 \"" + Path.Combine(appDir, "runtime", "Lib") + "\" \"" + Path.Combine(appDir, "app") + "\"", 1800000);
                // Load every native library once while the splash is up: the first load of freshly unpacked DLLs
                // waits for the antivirus scan, which would otherwise stall the first page for minutes.
                SetText(splash, "First start: checking the bundled libraries (only once)…");
                Run(Path.Combine(appDir, "runtime", "python.exe"), "-c \"import streamlit, numpy, pandas, scipy, sklearn, pyarrow, plotly, networkx, " +
                    "ortools.sat.python.cp_model, qiskit, qiskit_aer, qiskit_optimization, PIL.Image\"", 1800000);
                File.WriteAllText(marker, DateTime.UtcNow.ToString("o"));
            }

            int port = FreePort();
            SetText(splash, "Starting the local analysis server…");
            var psi = new ProcessStartInfo(Path.Combine(appDir, "runtime", "python.exe"),
                "-m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port " + port +
                " --browser.gatherUsageStats false --server.fileWatcherType none");
            psi.WorkingDirectory = Path.Combine(appDir, "app");
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            server = Process.Start(psi);
            string log = Path.Combine(root, "server.log");
            var logWriter = new StreamWriter(log, false) { AutoFlush = true };
            server.OutputDataReceived += (s, e) => { if (e.Data != null) lock (logWriter) logWriter.WriteLine(e.Data); };
            server.ErrorDataReceived += (s, e) => { if (e.Data != null) lock (logWriter) logWriter.WriteLine(e.Data); };
            server.BeginOutputReadLine();
            server.BeginErrorReadLine();

            string url = "http://127.0.0.1:" + port;
            if (!WaitHealthy(url + "/_stcore/health", server, 120))
                throw new Exception("The HydraQ server did not start. Details: " + log);

            splash.Close();
            splash = null;
            Process window = OpenAppWindow(url, Path.Combine(root, "browser-profile"));
            if (window != null)
                window.WaitForExit();                       // dedicated profile -> this process lives as long as the window
            else
                MessageBox.Show("HydraQ is running at " + url + "\nClose this message to stop it.", "HydraQ");
            return 0;
        }
        catch (Exception ex)
        {
            if (splash != null) splash.Close();
            MessageBox.Show(ex.Message, "HydraQ could not start", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        finally
        {
            if (server != null && !server.HasExited)
                Run("taskkill", "/T /F /PID " + server.Id, 15000);   // stops the server and any benchmark worker
        }
    }

    static Process OpenAppWindow(string url, string profile)
    {
        string pf = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86);
        string pf64 = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string[] browsers = {
            Path.Combine(pf, @"Microsoft\Edge\Application\msedge.exe"), Path.Combine(pf64, @"Microsoft\Edge\Application\msedge.exe"),
            Path.Combine(pf64, @"Google\Chrome\Application\chrome.exe"), Path.Combine(pf, @"Google\Chrome\Application\chrome.exe"),
            Path.Combine(local, @"Google\Chrome\Application\chrome.exe") };
        foreach (string exe in browsers)
        {
            if (!File.Exists(exe)) continue;
            return Process.Start(exe, "--app=" + url + " --user-data-dir=\"" + profile + "\" --no-first-run --no-default-browser-check --window-size=1440,920");
        }
        Process.Start(url);   // no Chromium browser: default browser tab
        return null;
    }

    static bool WaitHealthy(string url, Process server, int seconds)
    {
        for (int i = 0; i < seconds * 2; i++)
        {
            if (server.HasExited) return false;
            try
            {
                var req = (HttpWebRequest)WebRequest.Create(url);
                req.Timeout = 1500;
                using (var resp = (HttpWebResponse)req.GetResponse())
                    if (resp.StatusCode == HttpStatusCode.OK) return true;
            }
            catch (WebException) { }
            Thread.Sleep(500);
        }
        return false;
    }

    static int FreePort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int p = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return p;
    }

    static void Run(string exe, string args, int timeoutMs)
    {
        var psi = new ProcessStartInfo(exe, args) { UseShellExecute = false, CreateNoWindow = true };
        using (var p = Process.Start(psi))
        {
            if (!p.WaitForExit(timeoutMs)) { p.Kill(); throw new Exception(Path.GetFileName(exe) + " timed out"); }
            if (p.ExitCode != 0 && Path.GetFileName(exe) == "tar.exe") throw new Exception("Unpacking failed (tar exit code " + p.ExitCode + ").");
        }
    }

    static Form Splash(string text)
    {
        var f = new Form { FormBorderStyle = FormBorderStyle.None, StartPosition = FormStartPosition.CenterScreen, Size = new Size(460, 150),
                           BackColor = Color.FromArgb(11, 30, 51), ShowInTaskbar = true, Text = "HydraQ", TopMost = true };
        var title = new Label { Text = "HydraQ · Chennai Water Allocation Studio", ForeColor = Color.White, Font = new Font("Segoe UI", 13, FontStyle.Bold),
                                AutoSize = false, Bounds = new Rectangle(24, 28, 420, 32) };
        var msg = new Label { Name = "msg", Text = text, ForeColor = Color.FromArgb(191, 230, 247), Font = new Font("Segoe UI", 10),
                              AutoSize = false, Bounds = new Rectangle(24, 72, 420, 48) };
        f.Controls.Add(title);
        f.Controls.Add(msg);
        f.Show();
        Application.DoEvents();
        return f;
    }

    static void SetText(Form f, string text)
    {
        f.Controls["msg"].Text = text;
        Application.DoEvents();
    }
}
