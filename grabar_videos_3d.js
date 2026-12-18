// Graba los videos del visor 3D (docs/entorno3d.html) a MP4 con Playwright y ffmpeg.
//   python -m http.server 8765 -d docs &
//   node grabar_videos_3d.js logistica-drl results/videos/entorno3d_logistica.mp4 [velocidad] [fps]
// Cada cuadro se dibuja en un tiempo exacto del episodio (sin depender de la velocidad de la PC).
const { chromium } = require('playwright');
const { spawn } = require('child_process');
(async () => {
  const [id, out, speed, fps] = [process.argv[2], process.argv[3], +(process.argv[4]||1), +(process.argv[5]||24)];
  const b = await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  const p = await b.newPage({viewport:{width:1280,height:720}});
  p.on('pageerror', e => console.log('ERR', e.message));
  await p.goto('http://localhost:8765/entorno3d.html?grabar=1');
  await p.waitForFunction(() => window.__setup);
  const dur = await p.evaluate(id => window.__setup(id), id);
  const total = dur / speed + 2.5, n = Math.round(total * fps);
  const ff = spawn('ffmpeg', ['-y','-loglevel','error','-f','image2pipe','-framerate',String(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-movflags','+faststart',out]);
  const t0 = Date.now();
  for (let k = 0; k < n; k++) {
    const t = Math.min(dur, (k / fps) * speed);
    await p.evaluate(([t, dt]) => window.__frame(t, dt), [t, 1 / fps]);
    const buf = await p.screenshot({type:'jpeg', quality:92});
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
    if (k % 100 === 0) console.log(id, k, '/', n, ((Date.now()-t0)/1000).toFixed(0)+'s');
  }
  ff.stdin.end(); await new Promise(r => ff.on('close', r)); await b.close(); console.log('ok', out);
})();
