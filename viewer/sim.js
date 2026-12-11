/* Drift simulation in JavaScript: the same nonlinear model, observer and control laws as the
   Python code (drift/model.py, drift/sim.py, drift/controllers.py). All gains and the equilibrium
   table come from viewer_data.json, written by scripts/export_viewer.py. Works in a browser and in Node. */
(function (root) {
  "use strict";
  function loads(p) { var L = p.a + p.b; return [p.m * p.g * p.b / L, p.m * p.g * p.a / L]; }
  function fiala(alpha, C, Fz, mu, xi) {
    var mf = xi * mu * Fz, t = Math.tan(alpha), tsl = 3 * mf / C;
    if (Math.abs(t) < tsl) return -C * t + C * C / (3 * mf) * Math.abs(t) * t - C * C * C / (27 * mf * mf) * t * t * t;
    return -mf * Math.sign(alpha);
  }
  function xiRear(FxR, p) {
    var mF = p.mu * loads(p)[1];
    return Math.sqrt(Math.max(mF * mF - FxR * FxR, 1e-12)) / mF;
  }
  /* s = [beta, r, Ux, psi, X, Y]; env = {p, Fby (body side force N), wind (N), windDir (rad, world)} */
  function plant(s, u, env, out) {
    var p = env.p, beta = s[0], r = s[1], Ux = Math.max(s[2], 0.5), psi = s[3];
    var delta = u[0], FxR = u[1], Fz = loads(p), Uy = Ux * beta;
    var aF = Math.atan((Uy + p.a * r) / Ux) - delta, aR = Math.atan((Uy - p.b * r) / Ux);
    var FyF = fiala(aF, p.CF, Fz[0], p.mu, 1), FyR = fiala(aR, p.CR, Fz[1], p.mu, xiRear(FxR, p));
    var W = env.wind || 0, wd = env.windDir || 0;
    var Fbx = W * Math.cos(wd - psi), Fby = (env.Fby || 0) + W * Math.sin(wd - psi);
    var ay = (FyF + FyR + Fby) / p.m;
    out[0] = ay / Ux - r;
    out[1] = (p.a * FyF - p.b * FyR) / p.Iz;
    out[2] = (FxR - FyF * Math.sin(delta) + Fbx) / p.m + r * Ux * beta;
    out[3] = r;
    out[4] = Ux * Math.cos(psi) - Uy * Math.sin(psi);
    out[5] = Ux * Math.sin(psi) + Uy * Math.cos(psi);
    out.ay = ay; out.aR = aR; out.aF = aF;
    return out;
  }
  var k1 = [], k2 = [], k3 = [], k4 = [], tmp = [];
  function rk4(s, u, dt, env) {
    var i;
    plant(s, u, env, k1);
    for (i = 0; i < 6; i++) tmp[i] = s[i] + 0.5 * dt * k1[i];
    plant(tmp, u, env, k2);
    for (i = 0; i < 6; i++) tmp[i] = s[i] + 0.5 * dt * k2[i];
    plant(tmp, u, env, k3);
    for (i = 0; i < 6; i++) tmp[i] = s[i] + dt * k3[i];
    plant(tmp, u, env, k4);
    for (i = 0; i < 6; i++) s[i] += dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  }
  function speed(x) { return x[2] * Math.sqrt(1 + x[0] * x[0]); }
  function radius(x) { return speed(x) / x[1]; }
  function mv(M, v) { return M.map(function (row) { var a = 0; for (var j = 0; j < v.length; j++) a += row[j] * v[j]; return a; }); }

  /* Luenberger observer, nonlinear model copy, states [beta, r, Ux, d], sensors y = [r, Ux, ay]. */
  function Observer(D) {
    this.K = D.observer.K; this.p = D.params; this.xeq = D.design_center.x_eq;
    this.xh = this.xeq.slice(); this.d = 0; this.sd = [];
  }
  Observer.prototype.step = function (u, y, dt) {
    var xh = this.xh, sd = plant([xh[0], xh[1], xh[2], 0, 0, 0], u, { p: this.p, Fby: this.p.m * this.d }, this.sd);
    var e = [xh[1] - y[0], xh[2] - y[1], sd.ay - y[2]], c = mv(this.K, e);
    for (var i = 0; i < 3; i++) xh[i] += dt * (sd[i] + c[i]);
    this.d += dt * c[3];
  };

  /* Equilibrium table lookup (bilinear) for a reference (beta state, R). */
  function EqTable(D) { this.T = D.equilibrium_table; }
  EqTable.prototype.cell = function (bdeg, R) {
    var T = this.T, nb = T.beta_deg.length, nR = T.R.length;
    var fb = (bdeg - T.beta_deg[0]) / (T.beta_deg[1] - T.beta_deg[0]), fR = (R - T.R[0]) / (T.R[1] - T.R[0]);
    fb = Math.min(Math.max(fb, 0), nb - 1); fR = Math.min(Math.max(fR, 0), nR - 1);
    var ib = Math.min(Math.floor(fb), nb - 2), iR = Math.min(Math.floor(fR), nR - 2);
    return { ib: ib, iR: iR, tb: fb - ib, tR: fR - iR };
  };
  EqTable.prototype.lookup = function (ref) {
    var c = this.cell(Math.atan(-ref[0]) * 180 / Math.PI, ref[1]), rows = this.T.rows_by_R;
    var q = [rows[c.iR][c.ib], rows[c.iR][c.ib + 1], rows[c.iR + 1][c.ib], rows[c.iR + 1][c.ib + 1]];
    var w = [(1 - c.tR) * (1 - c.tb), (1 - c.tR) * c.tb, c.tR * (1 - c.tb), c.tR * c.tb], o = [0, 0, 0, 0, 0], ws = 0;
    for (var k = 0; k < 4; k++) if (q[k] && w[k] > 1e-12) { ws += w[k]; for (var j = 0; j < 5; j++) o[j] += w[k] * q[k][j]; }
    if (ws === 0) return null;
    for (var j2 = 0; j2 < 5; j2++) o[j2] /= ws;
    return o;                                   // [beta, r, Ux, delta, FxR]
  };
  EqTable.prototype.allowed = function (bdeg, R) {
    var T = this.T, ib = Math.round((bdeg - T.beta_deg[0]) / (T.beta_deg[1] - T.beta_deg[0]));
    var iR = Math.round((R - T.R[0]) / (T.R[1] - T.R[0]));
    if (ib < 0 || iR < 0 || ib >= T.beta_deg.length || iR >= T.R.length) return false;
    var q = T.rows_by_R[iR][ib];
    return !!(q && q[5]);
  };

  /* Control laws: law.u(xhat, ref, dt, sat) -> [delta, FxR]; ref = [beta state, R]. */
  function LQI(D, integral) {
    var dc = D.design_center;
    this.L = D.lqi.L; this.LI = D.lqi.L_I; this.Nx = D.lqi.N_x; this.Nu = D.lqi.N_u;
    this.xeq = dc.x_eq; this.ueq = dc.u_eq; this.ref0 = [dc.x_eq[0], radius(dc.x_eq)];
    this.z = [0, 0]; this.integral = integral !== false; this.name = "LQI";
  }
  LQI.prototype.u = function (xh, ref, dt, sat) {
    var dr = [ref[0] - this.ref0[0], ref[1] - this.ref0[1]], nx = mv(this.Nx, dr), nu = mv(this.Nu, dr);
    if (this.integral && !sat) { this.z[0] += dt * (xh[0] - ref[0]); this.z[1] += dt * (radius(xh) - ref[1]); }
    var dx = [xh[0] - this.xeq[0] - nx[0], xh[1] - this.xeq[1] - nx[1], xh[2] - this.xeq[2] - nx[2]];
    var a = mv(this.L, dx), b = this.integral ? mv(this.LI, this.z) : [0, 0];
    return [this.ueq[0] + nu[0] + a[0] + b[0], this.ueq[1] + nu[1] + a[1] + b[1]];
  };
  function Stanford(D) {
    this.p = D.params; this.Kb = D.stanford.K_beta; this.Kr = D.stanford.K_r; this.Ku = D.stanford.K_Ux;
    this.table = new EqTable(D); this.z = [0, 0]; this.mode = 1; this.name = "Stanford"; this.last = null;
  }
  Stanford.prototype.u = function (xh, ref) {
    var p = this.p, m = p.m, Iz = p.Iz, a = p.a, b = p.b, Fz = loads(p), mfF = p.mu * Fz[0], mfR = p.mu * Fz[1];
    var q = this.table.lookup(ref) || this.last; this.last = q;
    var beta = xh[0], r = xh[1], Ux = xh[2];
    var eb = beta - q[0], er = r - (q[1] + this.Kb * eb);
    var FxR = Math.min(Math.max(q[4] - m * this.Ku * (Ux - q[2]), 0), 0.999 * mfR);
    var FyR = Math.sqrt(mfR * mfR - FxR * FxR);
    var c = -this.Kr * er - this.Kb * r;
    var FyF = (c + b * FyR / Iz + this.Kb * FyR / (m * Ux)) / (a / Iz - this.Kb / (m * Ux));
    this.mode = 1;
    if (Math.abs(FyF) > mfF) {
      this.mode = 2; FyF = Math.sign(FyF) * mfF;
      FyR = (a * FyF / Iz - this.Kb * FyF / (m * Ux) - c) / (b / Iz + this.Kb / (m * Ux));
      FyR = Math.min(Math.max(FyR, 0), mfR);
      FxR = Math.sqrt(mfR * mfR - FyR * FyR);
    }
    var ta = -Math.sign(FyF) * (3 * mfF / p.CF) * (1 - Math.cbrt(1 - Math.min(Math.abs(FyF) / mfF, 1)));
    return [Math.atan(beta + a * r / Ux) - Math.atan(ta), FxR];
  };
  function PID(D, integral) {
    this.W = D.pid.W; this.Kp = D.pid.Kp; this.Ki = D.pid.Ki; this.Kd = D.pid.Kd; this.N = D.pid.N;
    this.ueq = D.design_center.u_eq; this.z = [0, 0]; this.w = null; this.integral = integral !== false; this.name = "PID";
  }
  PID.prototype.u = function (xh, ref, dt, sat) {
    var y = [xh[0], radius(xh)], v = [0, 0], i;
    if (!this.w) this.w = y.slice();
    for (i = 0; i < 2; i++) {
      var e = ref[i] - y[i], d = -this.N * (y[i] - this.w[i]);
      this.w[i] += dt * this.N * (y[i] - this.w[i]);
      if (this.integral && !sat) this.z[i] += dt * e;
      v[i] = this.Kp[i] * e + (this.integral ? this.Ki[i] * this.z[i] : 0) + this.Kd[i] * d;
    }
    var o = mv(this.W, v);
    return [this.ueq[0] + o[0], this.ueq[1] + o[1]];
  };
  function makeLaw(D, name, integral) {
    if (name === "Stanford") return new Stanford(D);
    if (name === "PID") return new PID(D, integral);
    return new LQI(D, integral);
  }

  function rng(seed) {                         // mulberry32 + Box-Muller
    var a = seed >>> 0;
    function uni() { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
    return function () { return Math.sqrt(-2 * Math.log(uni() + 1e-12)) * Math.cos(2 * Math.PI * uni()); };
  }

  /* One car: plant + observer + control law. cfg = {ctrl, integral, useEstimate, noise, mu, Fby, wind, windDir} */
  function Car(D, cfg) {
    this.D = D; this.cfg = cfg;
    var dc = D.design_center;
    this.s = dc.x_eq.concat([0, 0, 0]); this.u = dc.u_eq.slice(); this.sat = false; this.t = 0;
    this.obs = new Observer(D); this.law = makeLaw(D, cfg.ctrl, cfg.integral);
    this.env = { p: Object.assign({}, D.params) }; this.setEnv(cfg);
    this.gauss = rng(cfg.seed || 1); this.out = []; this.lost = false; this.ay = 0; this.aR = 0;
  }
  Car.prototype.setEnv = function (cfg) {
    this.cfg = cfg;
    this.env.p.mu = this.D.params.mu * (cfg.mu || 1);
    this.env.Fby = cfg.Fby || 0; this.env.wind = cfg.wind || 0; this.env.windDir = cfg.windDir || 0;
  };
  Car.prototype.setController = function (name, integral) {   // bumpless: new law starts with zero integrators
    if (this.law.name !== name) this.law = makeLaw(this.D, name, integral);
    else this.law.integral = integral;
  };
  Car.prototype.step = function (ref, dt) {
    if (this.lost) return;
    var lim = this.D.limits, ns = this.D.noise_std, s = this.s, o = plant(s, this.u, this.env, this.out);
    this.ay = o.ay; this.aR = o.aR;
    var y = [s[1], s[2], o.ay];
    if (this.cfg.noise) { y[0] += ns.r * this.gauss(); y[1] += ns.Ux * this.gauss(); y[2] += ns.ay * this.gauss(); }
    var xh = this.cfg.useEstimate === false ? s : this.obs.xh;
    var uc = this.law.u(xh, ref, dt, this.sat);
    var u = [Math.min(Math.max(uc[0], -lim.delta_max), lim.delta_max), Math.min(Math.max(uc[1], lim.FxR_min), lim.FxR_max)];
    this.sat = u[0] !== uc[0] || u[1] !== uc[1]; this.u = u;
    this.obs.step(u, y, dt);
    rk4(s, u, dt, this.env);
    this.t += dt;
    if (!isFinite(s[0]) || Math.abs(s[0]) > 3 || s[2] < 1 || s[1] < 0.02) this.lost = true;
  };
  Car.prototype.driftDeg = function () { return Math.atan(-this.s[0]) * 180 / Math.PI; };
  Car.prototype.driftHatDeg = function () { return Math.atan(-this.obs.xh[0]) * 180 / Math.PI; };
  Car.prototype.R = function () { return radius(this.s); };
  Car.prototype.rearSlipSpeed = function () { return Math.abs(this.s[2] * this.s[0] - this.D.params.b * this.s[1]); };

  var api = { Car: Car, EqTable: EqTable, plant: plant, radius: radius, speed: speed, loads: loads,
              tb: function (deg) { return -Math.tan(deg * Math.PI / 180); } };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.DriftSim = api;
})(this);
