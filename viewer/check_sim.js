/* node viewer/check_sim.js : runs the JavaScript simulation for the exported check scenario
   (LQI, observer in the loop, drift angle 23 -> 26 deg at t = 1 s) and compares with Python. */
const fs = require("fs"), path = require("path");
const S = require("./sim.js");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "viewer_data.json")));
const c = D.check, car = new S.Car(D, { ctrl: "LQI", integral: true, useEstimate: true });
const n = Math.round(c.t[c.t.length - 1] / D.dt), err = { beta: 0, r: 0, Ux: 0, delta: 0, FxR: 0 };
for (let k = 0; k <= n; k++) {
  const t = k * D.dt, ref = [S.tb(t >= 1 ? 26 : 23), 12], before = car.s.slice(0, 3);
  car.step(ref, D.dt);
  if (k % 100 === 0) {
    const i = k / 100;
    err.beta = Math.max(err.beta, Math.abs(before[0] - c.beta[i])); err.r = Math.max(err.r, Math.abs(before[1] - c.r[i]));
    err.Ux = Math.max(err.Ux, Math.abs(before[2] - c.Ux[i])); err.delta = Math.max(err.delta, Math.abs(car.u[0] - c.delta[i]));
    err.FxR = Math.max(err.FxR, Math.abs(car.u[1] - c.FxR[i]));
  }
}
console.log("Largest difference, browser code vs Python, over", c.t[c.t.length - 1], "s:");
console.log(err);
const ok = err.beta < 1e-6 && err.r < 1e-6 && err.Ux < 1e-6 && err.delta < 1e-6 && err.FxR < 1e-2;
console.log(ok ? "PASS" : "FAIL"); process.exit(ok ? 0 : 1);
