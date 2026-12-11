/* Live drift viewer: runs viewer/sim.js at a fixed 1 ms step and draws the car with three.js.
   Staged controls take effect on Apply; view controls are immediate. */
(function () {
  "use strict";
  var D = window.VIEWER_DATA, S = window.DriftSim, T3 = window.THREE;
  var DT = D.dt, DEG = 180 / Math.PI, table = new S.EqTable(D);
  var $ = function (id) { return document.getElementById(id); };
  var COL = { main: "#ff6b35", ghost: "#4cc9f0", target: "#e6e8ec", est: "#ffd166", pend: "#ff9f1c", limit: "#6d7686" };

  var DEFAULTS = { angle: 23, R: 12, windMode: "off", strength: 800, windDir: 90, mu: 100, ctrl: "LQI",
                   ghost: "none", integral: true, useEstimate: true, noise: false };
  var PRESETS = [
    { name: "1 Hold", title: "Steady hold at the design center", cfg: {}, events: [] },
    { name: "2 Angle step", title: "Drift angle 23 to 26 deg at 2 s", cfg: {}, events: [{ t: 2, set: { angle: 26 } }] },
    { name: "3 Radius step", title: "Radius 12 to 15 m at 2 s", cfg: {}, events: [{ t: 2, set: { R: 15 } }] },
    { name: "4 Integral", title: "800 N side force at 2 s, LQI with integral action (main car) and without (second car)", cfg: { ghost: "LQI no integral" }, events: [{ t: 2, set: { windMode: "side", strength: 800 } }] },
    { name: "5 vs Stanford", title: "Angle step at 2 s, radius step at 9 s, 800 N side force at 17 s", cfg: { ghost: "Stanford" },
      events: [{ t: 2, set: { angle: 26 } }, { t: 9, set: { R: 14 } }, { t: 17, set: { windMode: "side", strength: 800 } }] }
  ];

  var applied, pending, main, ghost, simT, acc, events, markers, hist, paused = false, speedMul = 1, camMode = "chase";
  var centre = { x: 0, y: 0 }, lastMark = {};

  // ---------- simulation ----------
  function carCfg(a, ctrlName) {
    var noInt = ctrlName === "LQI no integral";
    return { ctrl: noInt ? "LQI" : ctrlName, integral: noInt ? false : a.integral, useEstimate: a.useEstimate, noise: a.noise,
             mu: a.mu / 100, Fby: a.windMode === "side" ? a.strength : 0, wind: a.windMode === "world" ? a.strength : 0,
             windDir: a.windDir / DEG, seed: 7 };
  }
  function cloneCar(src, cfg) {            // second car starts from the first car's present state
    var c = new S.Car(D, cfg);
    c.s = src.s.slice(); c.u = src.u.slice(); c.obs.xh = src.obs.xh.slice(); c.obs.d = src.obs.d; c.t = src.t;
    return c;
  }
  function reset(preset) {
    applied = Object.assign({}, DEFAULTS, preset ? preset.cfg : {}); pending = Object.assign({}, applied);
    events = preset ? preset.events.slice() : [];
    main = new S.Car(D, carCfg(applied, applied.ctrl));
    ghost = applied.ghost === "none" ? null : new S.Car(D, carCfg(applied, applied.ghost));
    simT = 0; acc = 0; markers = [];
    hist = { t: [], b: [], bh: [], bt: [], R: [], Rt: [], d: [], F: [], z1: [], z2: [], dh: [], da: [], gb: [], gR: [], gd: [], gF: [] };
    var c = curvCentre(main, applied.R); centre.x = c.x; centre.y = c.y;
    scene3d.reset(); syncUI(); setPaused(false);
  }
  function applyPending() { commit(Object.assign({}, pending)); }
  function applyEvent(set) {               // a preset event changes only its own keys; other staged values stay pending
    Object.assign(pending, set); commit(Object.assign({}, applied, set));
  }
  function commit(next) {
    var prev = applied; applied = next;
    main.setController(applied.ctrl, applied.integral); main.setEnv(carCfg(applied, applied.ctrl));
    if (applied.ghost === "none") ghost = null;
    else if (!ghost || prev.ghost !== applied.ghost || ghost.lost) ghost = cloneCar(main, carCfg(applied, applied.ghost));
    else ghost.setEnv(carCfg(applied, applied.ghost));
    if (ghost && applied.ghost !== "LQI no integral") ghost.law.integral = applied.integral;
    markers.push(simT); scene3d.targetChanged(); syncUI();
  }
  function ref() { return [S.tb(applied.angle), applied.R]; }
  function curvCentre(car, R) {            // centre of a circle of radius R tangent to the present path
    var v = car.s[3] + Math.atan(car.s[0]);
    return { x: car.s[4] - R * Math.sin(v), y: car.s[5] + R * Math.cos(v) };
  }
  function lateralDisturbance(car) {       // applied lateral acceleration at the CG, m/s^2
    var e = car.env; return (e.Fby + e.wind * Math.sin(e.windDir - car.s[3])) / D.params.m;
  }
  var stepCount = 0;
  function stepSim() {
    while (events.length && simT >= events[0].t) applyEvent(events.shift().set);
    var r = ref();
    main.step(r, DT); if (ghost) ghost.step(r, DT);
    simT += DT; stepCount++;
    var c = curvCentre(main, applied.R), k = DT / 2.0;
    centre.x += k * (c.x - centre.x); centre.y += k * (c.y - centre.y);
    if (stepCount % 20 === 0) sample();
  }
  var HMAX = 1500;                         // 30 s at 20 ms
  function sample() {
    var h = hist, z = main.law.z || [0, 0];
    h.t.push(simT); h.b.push(main.driftDeg()); h.bh.push(main.driftHatDeg()); h.bt.push(applied.angle);
    h.R.push(main.R()); h.Rt.push(applied.R); h.d.push(main.u[0] * DEG); h.F.push(main.u[1] / 1000);
    h.z1.push(z[0] * DEG); h.z2.push(z[1]); h.dh.push(main.obs.d); h.da.push(lateralDisturbance(main));
    h.gb.push(ghost ? ghost.driftDeg() : NaN); h.gR.push(ghost ? ghost.R() : NaN);
    h.gd.push(ghost ? ghost.u[0] * DEG : NaN); h.gF.push(ghost ? ghost.u[1] / 1000 : NaN);
    if (h.t.length > HMAX) for (var key in h) h[key].shift();
  }

  // ---------- 3D scene ----------
  var scene3d = (function () {
    var renderer = new T3.WebGLRenderer({ canvas: $("gl"), antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    var scene = new T3.Scene(); scene.background = new T3.Color(0x20242b); scene.fog = new T3.Fog(0x20242b, 70, 190);
    var camera = new T3.PerspectiveCamera(50, 1, 0.1, 500);
    scene.add(new T3.HemisphereLight(0xdfe8ff, 0x30343c, 0.95));
    var sun = new T3.DirectionalLight(0xffffff, 0.75); sun.position.set(30, 60, 20); scene.add(sun);
    var ground = new T3.Mesh(new T3.PlaneGeometry(800, 800), new T3.MeshLambertMaterial({ color: 0x2b2f37 }));
    ground.rotation.x = -Math.PI / 2; scene.add(ground);
    var grid = new T3.GridHelper(800, 160, 0x3a3f49, 0x33373f); grid.position.y = 0.005; scene.add(grid);

    function ring(R, w, color, opacity, dashed) {
      var g;
      if (!dashed) g = new T3.RingGeometry(R - w / 2, R + w / 2, 160);
      else {
        var parts = [], n = 48, pos = [];
        for (var i = 0; i < n; i++) {
          var a0 = i / n * 2 * Math.PI, a1 = a0 + Math.PI / n, q = [[R - w / 2, a0], [R + w / 2, a0], [R + w / 2, a1], [R - w / 2, a1]]
            .map(function (c) { return [c[0] * Math.cos(c[1]), c[0] * Math.sin(c[1]), 0]; });
          parts.push(q[0], q[1], q[2], q[0], q[2], q[3]);
        }
        parts.forEach(function (v) { pos.push(v[0], v[1], v[2]); });
        g = new T3.BufferGeometry(); g.setAttribute("position", new T3.Float32BufferAttribute(pos, 3));
      }
      var m = new T3.Mesh(g, new T3.MeshBasicMaterial({ color: color, transparent: true, opacity: opacity, side: T3.DoubleSide, depthWrite: false }));
      m.rotation.x = -Math.PI / 2; return m;
    }
    var targetRing = null, pendRing = null, ringR = 0, pendR = 0;
    function setRings() {
      if (ringR !== applied.R) { if (targetRing) scene.remove(targetRing); targetRing = ring(applied.R, 0.16, 0xf2f2f2, 0.85); targetRing.position.y = 0.012; scene.add(targetRing); ringR = applied.R; }
      var want = pending.R !== applied.R ? pending.R : 0;
      if (pendR !== want) { if (pendRing) scene.remove(pendRing); pendRing = null; if (want) { pendRing = ring(want, 0.16, 0xff9f1c, 0.9, true); pendRing.position.y = 0.014; scene.add(pendRing); } pendR = want; }
    }

    /* Car styled after Stanford's P1 by-wire test car: open tube frame, roll hoop, two seats, exposed
       wheels, battery box behind the seats. Model dimensions: a = 1.35 m, b = 1.15 m (wheelbase 2.5 m);
       the track width (1.56 m) and the frame shape are approximate, built from primitives. */
    function makeCar(color, opacity) {
      var g = new T3.Group(), tr = opacity < 1, TW = 0.78, A = D.params.a, Bx = -D.params.b;
      function mat(c) { return new T3.MeshLambertMaterial({ color: c, transparent: tr, opacity: opacity }); }
      var P1LOOK = { frame: 0x1b1d21, panel: 0xc9ccd1 };   // assumed P1 colors: black tube frame, bare aluminium panels
      var frame = mat(tr ? color : P1LOOK.frame), panel = mat(tr ? color : P1LOOK.panel), dark = mat(0x15171b), grey = mat(0x8a8f99), seat = mat(0x23262c), batt = mat(0x4a5160);
      var up = new T3.Vector3(0, 1, 0);
      function tube(p, q, r, m) {
        var a = new T3.Vector3(p[0], p[1], p[2]), b = new T3.Vector3(q[0], q[1], q[2]), d = b.clone().sub(a);
        var me = new T3.Mesh(new T3.CylinderGeometry(r, r, d.length(), 8), m || frame);
        me.position.copy(a).addScaledVector(d, 0.5); me.quaternion.setFromUnitVectors(up, d.clone().normalize()); g.add(me); return me;
      }
      function both(p, q, r, m) { tube(p, q, r, m); tube([p[0], p[1], -p[2]], [q[0], q[1], -q[2]], r, m); }
      function box(w, h, d, x, y, z, m) { var me = new T3.Mesh(new T3.BoxGeometry(w, h, d), m); me.position.set(x, y, z); g.add(me); return me; }
      var R = 0.035;
      both([1.85, 0.30, 0.30], [0.55, 0.30, 0.52], R); both([0.55, 0.30, 0.52], [-1.55, 0.30, 0.52], R);      // lower rails
      both([1.85, 0.30, 0.30], [1.85, 0.62, 0.30], R); both([1.85, 0.62, 0.30], [0.55, 0.86, 0.50], R);       // nose, upper front rails
      both([0.55, 0.30, 0.52], [0.55, 0.86, 0.50], R); tube([0.55, 0.86, 0.50], [0.55, 0.86, -0.50], R);      // dash hoop
      tube([1.85, 0.30, 0.30], [1.85, 0.30, -0.30], R); tube([1.85, 0.62, 0.30], [1.85, 0.62, -0.30], R);
      both([-0.50, 0.30, 0.52], [-0.50, 1.38, 0.46], R * 1.2); tube([-0.50, 1.38, 0.46], [-0.50, 1.38, -0.46], R * 1.2);   // roll hoop
      both([0.55, 0.86, 0.50], [-0.50, 0.95, 0.50], R);                                                       // side rails
      both([-0.50, 1.38, 0.46], [-1.55, 0.62, 0.45], R); both([-1.55, 0.30, 0.52], [-1.55, 0.62, 0.45], R);   // rear braces
      tube([-1.55, 0.62, 0.45], [-1.55, 0.62, -0.45], R); tube([-1.55, 0.30, 0.52], [-1.55, 0.30, -0.52], R);
      both([-0.50, 0.95, 0.50], [-1.55, 0.62, 0.45], R);
      [0.545, -0.545].forEach(function (z) { box(2.05, 0.36, 0.02, -0.52, 0.47, z, panel); });                    // flat side panels
      var nose = box(1.36, 0.02, 0.78, 1.2, 0.75, 0, panel); nose.rotation.z = -0.183;                          // sloping nose panel
      [1, -1].forEach(function (sgn) { var p = box(1.34, 0.32, 0.02, 1.2, 0.46, sgn * 0.42, panel); p.rotation.y = sgn * 0.168; });
      var halo = new T3.Mesh(new T3.RingGeometry(2.05, 2.2, 48), new T3.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.55, side: T3.DoubleSide, depthWrite: false }));
      halo.rotation.x = -Math.PI / 2; halo.position.set(0.1, 0.03, 0); g.add(halo);                             // identifies the car in the legend color
      box(3.3, 0.03, 1.0, 0.15, 0.27, 0, dark);                                                               // floor
      box(0.85, 0.42, 0.86, -1.03, 0.52, 0, batt);                                                            // battery box
      box(0.5, 0.2, 0.5, 1.45, 0.42, 0, batt);                                                                // steering motors
      [0.25, -0.25].forEach(function (z) { box(0.46, 0.08, 0.40, -0.05, 0.42, z, seat); box(0.10, 0.62, 0.40, -0.33, 0.72, z, seat).rotation.z = 0.18; });
      var sw = new T3.Mesh(new T3.TorusGeometry(0.16, 0.022, 6, 16), dark); sw.position.set(0.38, 0.86, -0.25); sw.rotation.y = Math.PI / 2; sw.rotation.z = 0; g.add(sw);
      tube([0.55, 0.80, 0.25 * -1], [0.38, 0.86, -0.25], 0.02, dark);
      [A, Bx].forEach(function (x) {                                                                          // suspension arms
        both([x + 0.22, 0.30, 0.42], [x, 0.24, TW - 0.14], 0.02, grey); both([x - 0.22, 0.30, 0.42], [x, 0.24, TW - 0.14], 0.02, grey);
        both([x + 0.18, 0.60, 0.40], [x, 0.42, TW - 0.14], 0.02, grey); both([x - 0.18, 0.60, 0.40], [x, 0.42, TW - 0.14], 0.02, grey);
      });
      var wg = new T3.CylinderGeometry(0.31, 0.31, 0.22, 20); wg.rotateX(Math.PI / 2);
      var hg = new T3.CylinderGeometry(0.17, 0.17, 0.24, 12); hg.rotateX(Math.PI / 2);
      var wheels = [], steer = [];
      [[A, TW], [A, -TW], [Bx, TW], [Bx, -TW]].forEach(function (pz, i) {
        var pivot = new T3.Group(); pivot.position.set(pz[0], 0.31, -pz[1]);
        var w = new T3.Mesh(wg, dark); pivot.add(w);
        var hub = new T3.Group(); hub.add(new T3.Mesh(hg, grey));
        var spoke = new T3.Mesh(new T3.BoxGeometry(0.44, 0.05, 0.25), dark); hub.add(spoke); pivot.add(hub);
        g.add(pivot); wheels.push([w, hub]); if (i < 2) steer.push(pivot);
      });
      var vel = new T3.ArrowHelper(new T3.Vector3(1, 0, 0), new T3.Vector3(0, 1.55, 0), 3, 0x7CFC8A, 0.6, 0.3); g.add(vel);
      scene.add(g);
      return { g: g, wheels: wheels, steer: steer, vel: vel, spin: 0 };
    }
    var carMain = makeCar(0xff6b35, 1), carGhost = makeCar(0x4cc9f0, 0.5);

    function poseCar(obj, car, dts) {
      var s = car.s; obj.g.visible = true; obj.g.position.set(s[4], 0, -s[5]); obj.g.rotation.y = s[3];
      obj.steer[0].rotation.y = obj.steer[1].rotation.y = car.u[0];
      obj.spin -= S.speed(s) / 0.31 * dts;
      obj.wheels.forEach(function (w) { w[0].rotation.z = obj.spin; w[1].rotation.z = obj.spin; });
      var b = Math.atan(s[0]); obj.vel.setDirection(new T3.Vector3(Math.cos(b), 0, -Math.sin(b)));
      obj.vel.setLength(Math.max(S.speed(s) * 0.4, 0.8), 0.6, 0.3);
    }

    // tire marks: ring buffer of quads, one strip per rear wheel
    function Marks(rgb) {
      this.n = 6000; this.i = 0; this.prev = [null, null]; this.rgb = rgb;
      this.pos = new Float32Array(this.n * 18); this.col = new Float32Array(this.n * 24);
      var g = new T3.BufferGeometry();
      g.setAttribute("position", new T3.BufferAttribute(this.pos, 3)); g.setAttribute("color", new T3.BufferAttribute(this.col, 4));
      this.mesh = new T3.Mesh(g, new T3.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: T3.DoubleSide }));
      this.mesh.frustumCulled = false; this.mesh.position.y = 0.02; scene.add(this.mesh);
    }
    Marks.prototype.clear = function () { this.pos.fill(0); this.col.fill(0); this.i = 0; this.prev = [null, null]; this.touch(); };
    Marks.prototype.touch = function () { this.mesh.geometry.attributes.position.needsUpdate = true; this.mesh.geometry.attributes.color.needsUpdate = true; };
    Marks.prototype.add = function (car) {
      var s = car.s, c = Math.cos(s[3]), sn = Math.sin(s[3]), b = D.params.b, alpha = Math.min(0.75, 0.12 + car.rearSlipSpeed() / 7);
      for (var w = 0; w < 2; w++) {
        var ly = w ? -0.78 : 0.78, e = [];
        [ly - 0.12, ly + 0.12].forEach(function (y) { e.push([s[4] - b * c - y * sn, -(s[5] - b * sn + y * c)]); });
        var p = this.prev[w];
        if (p && Math.abs(p[0][0] - e[0][0]) + Math.abs(p[0][1] - e[0][1]) < 2.5) {
          var o = this.i * 18, v = [p[0], p[1], e[1], p[0], e[1], e[0]], oc = this.i * 24;
          for (var k = 0; k < 6; k++) {
            this.pos[o + 3 * k] = v[k][0]; this.pos[o + 3 * k + 1] = 0; this.pos[o + 3 * k + 2] = v[k][1];
            this.col[oc + 4 * k] = this.rgb[0]; this.col[oc + 4 * k + 1] = this.rgb[1]; this.col[oc + 4 * k + 2] = this.rgb[2]; this.col[oc + 4 * k + 3] = alpha;
          }
          this.i = (this.i + 1) % this.n;
        }
        this.prev[w] = e;
      }
      this.touch();
    };
    var marksMain = new Marks([0.03, 0.03, 0.035]), marksGhost = new Marks([0.05, 0.16, 0.2]);

    // smoke: pool of sprites
    var smokeTex = (function () {
      var c = document.createElement("canvas"); c.width = c.height = 64; var x = c.getContext("2d");
      var g = x.createRadialGradient(32, 32, 2, 32, 32, 32); g.addColorStop(0, "rgba(255,255,255,0.9)"); g.addColorStop(1, "rgba(255,255,255,0)");
      x.fillStyle = g; x.fillRect(0, 0, 64, 64); return new T3.CanvasTexture(c);
    })();
    var smoke = [], smokeNext = 0, smokeDebt = 0;
    for (var i = 0; i < 140; i++) {
      var sp = new T3.Sprite(new T3.SpriteMaterial({ map: smokeTex, transparent: true, opacity: 0, depthWrite: false, color: 0xdadde2 }));
      sp.visible = false; scene.add(sp); smoke.push({ sp: sp, life: 0, v: [0, 0, 0] });
    }
    function emitSmoke(car, dts) {
      smokeDebt += dts * 45 * Math.min(car.rearSlipSpeed() / 4, 1.5);
      var s = car.s, c = Math.cos(s[3]), sn = Math.sin(s[3]), b = D.params.b;
      while (smokeDebt >= 1) {
        smokeDebt -= 1; var q = smoke[smokeNext]; smokeNext = (smokeNext + 1) % smoke.length;
        var y = Math.random() < 0.5 ? 0.78 : -0.78;
        q.sp.position.set(s[4] - b * c - y * sn + (Math.random() - 0.5) * 0.3, 0.25, -(s[5] - b * sn + y * c) + (Math.random() - 0.5) * 0.3);
        var wx = 0, wz = 0, e = car.env; if (e.wind) { wx = 2.5 * Math.cos(e.windDir); wz = -2.5 * Math.sin(e.windDir); }
        q.v = [wx + (Math.random() - 0.5) * 0.6, 0.5 + Math.random() * 0.5, wz + (Math.random() - 0.5) * 0.6]; q.life = 1; q.sp.visible = true;
      }
    }
    function updateSmoke(dts) {
      smoke.forEach(function (q) {
        if (q.life <= 0) return;
        q.life -= dts / 1.6; if (q.life <= 0) { q.sp.visible = false; return; }
        q.sp.position.x += q.v[0] * dts; q.sp.position.y += q.v[1] * dts; q.sp.position.z += q.v[2] * dts;
        var sc = 0.7 + 2.6 * (1 - q.life); q.sp.scale.set(sc, sc, sc); q.sp.material.opacity = 0.32 * q.life;
      });
    }

    // wind: arrow and streaks
    var windArrow = new T3.ArrowHelper(new T3.Vector3(1, 0, 0), new T3.Vector3(), 3, 0x9ad1ff, 1.0, 0.6); scene.add(windArrow);
    var NS = 70, streakPos = new Float32Array(NS * 6), streakBase = [];
    for (var j = 0; j < NS; j++) streakBase.push([(Math.random() - 0.5) * 70, 0.6 + Math.random() * 3.5, (Math.random() - 0.5) * 70, Math.random()]);
    var sg = new T3.BufferGeometry(); sg.setAttribute("position", new T3.BufferAttribute(streakPos, 3));
    var streaks = new T3.LineSegments(sg, new T3.LineBasicMaterial({ color: 0xbfe3ff, transparent: true, opacity: 0.45 })); streaks.frustumCulled = false; scene.add(streaks);
    function updateWind(tNow) {
      var a = applied, s = main.s;
      windArrow.visible = a.windMode !== "off" && a.strength > 0; streaks.visible = a.windMode === "world" && a.strength > 0;
      if (!windArrow.visible) return;
      var len = 1.5 + a.strength / 400, dir;
      if (a.windMode === "side") dir = new T3.Vector3(-Math.sin(s[3]), 0, -Math.cos(s[3]));
      else dir = new T3.Vector3(Math.cos(a.windDir / DEG), 0, -Math.sin(a.windDir / DEG));
      windArrow.setDirection(dir); windArrow.setLength(len, 0.9, 0.55);
      windArrow.position.set(s[4], 1.5, -s[5]).addScaledVector(dir, -(len + 1.3));
      if (streaks.visible) {
        var sp = 6 + a.strength / 100;
        for (var k = 0; k < NS; k++) {
          var b = streakBase[k], along = ((b[3] * 70 + tNow * sp) % 70) - 35, px = -dir.z * b[0], pz = dir.x * b[0];
          var x0 = s[4] + px + dir.x * along, z0 = -s[5] + pz + dir.z * along;
          streakPos[6 * k] = x0; streakPos[6 * k + 1] = b[1]; streakPos[6 * k + 2] = z0;
          streakPos[6 * k + 3] = x0 + dir.x * 2.2; streakPos[6 * k + 4] = b[1]; streakPos[6 * k + 5] = z0 + dir.z * 2.2;
        }
        sg.attributes.position.needsUpdate = true;
      }
    }

    // camera
    var orbit = { az: 0.6, el: 0.75, dist: 38 }, camPos = new T3.Vector3(0, 6, 12), camTgt = new T3.Vector3(), chaseDir = null, drag = null;
    var cv = $("gl");
    cv.addEventListener("pointerdown", function (e) { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener("pointerup", function () { drag = null; });
    cv.addEventListener("pointermove", function (e) {
      if (!drag || camMode !== "orbit") return;
      orbit.az -= (e.clientX - drag[0]) * 0.006; orbit.el = Math.min(1.5, Math.max(0.12, orbit.el + (e.clientY - drag[1]) * 0.005)); drag = [e.clientX, e.clientY];
    });
    cv.addEventListener("wheel", function (e) { e.preventDefault(); orbit.dist = Math.min(120, Math.max(8, orbit.dist * (e.deltaY > 0 ? 1.1 : 0.9))); }, { passive: false });
    function updateCamera(dtr, snap) {
      var s = main.s, car = new T3.Vector3(s[4], 0, -s[5]), c = new T3.Vector3(centre.x, 0, -centre.y), wantP, wantT, k = snap ? 1 : 1 - Math.exp(-dtr * 5);
      camera.up.set(0, 1, 0);
      if (camMode === "chase") {
        var v = s[3] + Math.atan(s[0]) * 0.6, d = new T3.Vector3(Math.cos(v), 0, -Math.sin(v));
        if (!chaseDir || snap) chaseDir = d.clone(); else chaseDir.lerp(d, 1 - Math.exp(-dtr * 3)).normalize();
        wantP = car.clone().addScaledVector(chaseDir, -10.5); wantP.y = 5.2; wantT = car.clone().addScaledVector(chaseDir, 2.5); wantT.y = 0.6;
      } else if (camMode === "top") {
        wantT = c; wantP = c.clone(); wantP.y = Math.max(applied.R, pending.R) * 2.6 + 12; camera.up.set(0, 0, -1);
      } else {
        wantT = c; wantP = new T3.Vector3(c.x + orbit.dist * Math.cos(orbit.el) * Math.sin(orbit.az), orbit.dist * Math.sin(orbit.el), c.z + orbit.dist * Math.cos(orbit.el) * Math.cos(orbit.az));
      }
      camPos.lerp(wantP, k); camTgt.lerp(wantT, k); camera.position.copy(camPos); camera.lookAt(camTgt);
    }
    function resize() {
      var w = cv.clientWidth, h = cv.clientHeight;
      if (cv.width !== Math.floor(w * renderer.getPixelRatio()) || cv.height !== Math.floor(h * renderer.getPixelRatio())) {
        renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
      }
    }
    var snapNext = true, markDist = { m: 0, g: 0 };
    return {
      reset: function () { marksMain.clear(); marksGhost.clear(); smoke.forEach(function (q) { q.life = 0; q.sp.visible = false; }); snapNext = true; ringR = -1; },
      targetChanged: function () { },
      snap: function () { snapNext = true; },
      frame: function (dtr, dts) {
        resize(); setRings();
        targetRing.position.x = centre.x; targetRing.position.z = -centre.y;
        if (pendRing) { var pc = curvCentre(main, pending.R); pendRing.position.x = pc.x; pendRing.position.z = -pc.y; }
        poseCar(carMain, main, dts);
        if (ghost) poseCar(carGhost, ghost, dts); else { carGhost.g.visible = false; marksGhost.prev = [null, null]; }
        if (dts > 0) {
          markDist.m += S.speed(main.s) * dts; if (markDist.m > 0.12 && !main.lost) { markDist.m = 0; marksMain.add(main); }
          if (ghost) { markDist.g += S.speed(ghost.s) * dts; if (markDist.g > 0.12 && !ghost.lost) { markDist.g = 0; marksGhost.add(ghost); } }
          if (!main.lost) emitSmoke(main, dts); updateSmoke(dts);
        }
        updateWind(simT); updateCamera(dtr, snapNext); snapNext = false;
        renderer.render(scene, camera);
      }
    };
  })();

  // ---------- graphs ----------
  var GRAPHS = [
    { id: "g_b", short: "Angle", title: "Drift angle (deg)", on: true, minSpan: 4,
      series: [["bt", COL.target, 1, "target"], ["bh", COL.est, 1, "estimate"], ["gb", COL.ghost, 1.6, "second car"], ["b", COL.main, 2, "true"]], pend: "angle" },
    { id: "g_R", short: "Radius", title: "Radius R = V/r (m)", on: true, minSpan: 2,
      series: [["Rt", COL.target, 1, "target"], ["gR", COL.ghost, 1.6, "second car"], ["R", COL.main, 2, "true"]], pend: "R" },
    { id: "g_d", short: "Steering", title: "Steering angle (deg)", on: true, minSpan: 6, series: [["gd", COL.ghost, 1.6, "second car"], ["d", COL.main, 2, "steering"]], limits: [-23, 23] },
    { id: "g_F", short: "Drive", title: "Rear drive force (kN)", on: true, minSpan: 1.5, series: [["gF", COL.ghost, 1.6, "second car"], ["F", COL.main, 2, "drive force"]], limits: [0, D.limits.FxR_max / 1000] },
    { id: "g_z", short: "Integrators", title: "Integrator states", on: false, minSpan: 0.5, series: [["z1", COL.main, 2, "angle (deg s)"], ["z2", COL.est, 2, "radius (m s)"]] },
    { id: "g_w", short: "Disturbance", title: "Side disturbance (m/s^2)", on: false, minSpan: 0.4, series: [["da", COL.target, 1.4, "applied"], ["dh", COL.est, 2, "observer estimate"]] }
  ];
  GRAPHS.forEach(function (g) {
    var c = document.createElement("canvas"); c.id = g.id; $("graphs").appendChild(c); g.cv = c; c.hidden = !g.on; c.style.display = g.on ? "block" : "none";
    var l = document.createElement("label"), cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = g.on;
    cb.addEventListener("change", function () { g.on = cb.checked; c.hidden = !g.on; c.style.display = g.on ? "block" : "none"; });
    l.appendChild(cb); l.appendChild(document.createTextNode(" " + g.short)); $("graphToggles").appendChild(l);
  });
  var WIN = 20;
  function drawGraph(g) {
    var cv = g.cv, dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
    if (!W) return;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    var x = cv.getContext("2d"); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    var t1 = Math.max(simT, WIN), t0 = t1 - WIN, h = hist, n = h.t.length, i0 = 0;
    while (i0 < n && h.t[i0] < t0) i0++;
    var lo = Infinity, hi = -Infinity;
    g.series.forEach(function (s) { var a = h[s[0]]; for (var i = i0; i < n; i++) { var v = a[i]; if (v === v) { if (v < lo) lo = v; if (v > hi) hi = v; } } });
    var pv = g.pend && pending[g.pend] !== applied[g.pend] ? pending[g.pend] : null;
    if (pv !== null) { lo = Math.min(lo, pv); hi = Math.max(hi, pv); }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    var span = Math.max(hi - lo, g.minSpan), mid = (hi + lo) / 2; lo = mid - span * 0.6; hi = mid + span * 0.6;
    var L = 44, Rr = 6, Tp = 20, B = 4, X = function (t) { return L + (t - t0) / WIN * (W - L - Rr); }, Y = function (v) { return Tp + (hi - v) / (hi - lo) * (H - Tp - B); };
    x.font = "13px system-ui, sans-serif"; x.fillStyle = "#9aa3b2"; x.textBaseline = "top"; x.fillText(g.title, 6, 3);
    var lx = W - 6; x.textAlign = "right";
    g.series.slice().reverse().forEach(function (s) {
      if (s[0][0] === "g" && !ghost) return;
      x.fillStyle = s[1]; x.fillText(s[3], lx, 3); lx -= x.measureText(s[3]).width + 10;
    });
    x.textAlign = "left"; x.fillStyle = "#6d7686"; x.textBaseline = "middle";
    [lo + (hi - lo) * 0.1, (lo + hi) / 2, hi - (hi - lo) * 0.1].forEach(function (v) {
      x.fillText(v.toFixed(Math.abs(hi - lo) < 5 ? 2 : 1), 4, Y(v)); x.strokeStyle = "#23262c"; x.lineWidth = 1; x.beginPath(); x.moveTo(L, Y(v)); x.lineTo(W - Rr, Y(v)); x.stroke();
    });
    x.save(); x.beginPath(); x.rect(L, Tp, W - L - Rr, H - Tp - B); x.clip();
    if (g.limits) { x.strokeStyle = COL.limit; x.setLineDash([3, 3]); g.limits.forEach(function (v) { x.beginPath(); x.moveTo(L, Y(v)); x.lineTo(W, Y(v)); x.stroke(); }); x.setLineDash([]); }
    x.strokeStyle = "#566070"; x.lineWidth = 1; markers.forEach(function (tm) { if (tm >= t0) { x.beginPath(); x.moveTo(X(tm), Tp); x.lineTo(X(tm), H); x.stroke(); } });
    g.series.forEach(function (s) {
      var a = h[s[0]], pen = false; x.strokeStyle = s[1]; x.lineWidth = s[2]; x.beginPath();
      for (var i = i0; i < n; i++) { var v = a[i]; if (v !== v) { pen = false; continue; } if (pen) x.lineTo(X(h.t[i]), Y(v)); else { x.moveTo(X(h.t[i]), Y(v)); pen = true; } }
      x.stroke();
    });
    if (pv !== null) { x.strokeStyle = COL.pend; x.lineWidth = 1.5; x.setLineDash([6, 4]); x.beginPath(); x.moveTo(L, Y(pv)); x.lineTo(W, Y(pv)); x.stroke(); x.setLineDash([]); }
    x.restore();
  }

  // ---------- controls ----------
  var RANGES = { angle: ["oAngle", function (v) { return v.toFixed(1) + " deg"; }], R: ["oR", function (v) { return v.toFixed(1) + " m"; }],
                 strength: ["oStrength", function (v) { return v + " N"; }], windDir: ["oDir", function (v) { return v + " deg"; }], mu: ["oMu", function (v) { return v + " %"; }] };
  var SELECTS = ["windMode", "ctrl", "ghost"], CHECKS = ["integral", "useEstimate", "noise"];
  function changed() { for (var k in pending) if (pending[k] !== applied[k]) return true; return false; }
  function syncUI() {
    Object.keys(RANGES).forEach(function (k) { $(k).value = pending[k]; var o = $(RANGES[k][0]); o.textContent = RANGES[k][1](pending[k]); o.className = pending[k] !== applied[k] ? "pending" : ""; });
    SELECTS.forEach(function (k) { $(k).value = pending[k]; }); CHECKS.forEach(function (k) { $(k).checked = pending[k]; });
    $("dirRow").style.display = $("dirHint").style.display = pending.windMode === "world" ? "" : "none";
    var ok = table.allowed(pending.angle, pending.R), ch = changed();
    $("apply").disabled = !ok || !ch; $("revert").disabled = !ch;
    $("applyMsg").textContent = !ok ? "Outside the allowed region (steering within 80% of lock, front grip under 90%)."
      : ch ? "Changes are staged. Press Apply." : "";
    $("legMain").textContent = applied.ctrl + (applied.integral || applied.ctrl === "Stanford" ? "" : ", integral off");
    $("legGhostWrap").hidden = !ghost; $("legGhost").textContent = applied.ghost === "LQI no integral" ? "LQI, integral off" : applied.ghost;
  }
  Object.keys(RANGES).forEach(function (k) { $(k).addEventListener("input", function () { pending[k] = parseFloat($(k).value); syncUI(); }); });
  SELECTS.forEach(function (k) { $(k).addEventListener("change", function () { pending[k] = $(k).value; syncUI(); }); });
  CHECKS.forEach(function (k) { $(k).addEventListener("change", function () { pending[k] = $(k).checked; syncUI(); }); });
  $("apply").onclick = function () { if (!$("apply").disabled) applyPending(); };
  $("revert").onclick = function () { pending = Object.assign({}, applied); syncUI(); };
  $("reset").onclick = $("bannerReset").onclick = function () { reset(null); };
  function setPaused(p) { paused = p; $("pause").textContent = p ? "Play" : "Pause"; $("pause").className = p ? "on" : ""; $("pausedTag").hidden = !p; }
  $("pause").addEventListener("click", function () { setPaused(!paused); });
  function segment(id, options, get, set) {       // row of buttons, one active
    var el = $(id), btns = [];
    function paint() { btns.forEach(function (b, i) { b.className = options[i][0] === get() ? "on" : ""; }); }
    options.forEach(function (o) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = o[1];
      b.addEventListener("click", function () { set(o[0]); paint(); b.blur(); }); el.appendChild(b); btns.push(b);
    });
    paint(); return paint;
  }
  segment("speed", [[0.1, "0.1x"], [0.25, "0.25x"], [0.5, "0.5x"], [1, "1x"], [2, "2x"]], function () { return speedMul; }, function (v) { speedMul = v; });
  var paintCam = segment("camera", [["chase", "Chase"], ["top", "Top"], ["orbit", "Orbit"]], function () { return camMode; }, function (v) { camMode = v; });
  PRESETS.forEach(function (p) { var b = document.createElement("button"); b.textContent = p.name; b.title = p.title; b.onclick = function () { reset(p); }; $("presets").appendChild(b); });
  document.addEventListener("click", function (e) {      // keep keyboard focus off buttons, so Space never re-clicks one
    var b = e.target.closest ? e.target.closest("button") : null; if (b) b.blur();
  });
  window.addEventListener("keydown", function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var el = e.target, tag = el.tagName, key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
    if (tag === "INPUT") {
      if (el.type !== "range" && el.type !== "checkbox") return;          // text inputs keep every key
      if (key === " " || key.indexOf("Arrow") === 0 || key === "Home" || key === "End" || key === "PageUp" || key === "PageDown" || key === "Tab") return;
    }
    if (key === " ") { e.preventDefault(); setPaused(!paused); }
    else if (key === "r") reset(null);
    else if (key === "Enter") { e.preventDefault(); $("apply").click(); }
    else if (key === "c") { var m = ["chase", "top", "orbit"]; camMode = m[(m.indexOf(camMode) + 1) % 3]; paintCam(); }
    else if (key >= "1" && key <= "5") reset(PRESETS[+key - 1]);
  });

  function hud() {
    var s = main.s, txt = "t " + simT.toFixed(1) + " s   speed " + S.speed(s).toFixed(1) + " m/s\n" +
      "drift angle " + main.driftDeg().toFixed(1) + " deg (target " + applied.angle.toFixed(1) + ")\n" +
      "radius " + main.R().toFixed(2) + " m (target " + applied.R.toFixed(1) + ")\n" +
      "steering " + (main.u[0] * DEG).toFixed(1) + " deg   drive " + (main.u[1] / 1000).toFixed(2) + " kN" + (main.sat ? "   AT LIMIT" : "");
    $("hud").textContent = txt;
    var da = main.driftDeg();
    $("banner").hidden = !main.lost; if (main.lost) $("bannerText").textContent = "The car left the drift (spun or straightened).";
    var note = ghost && ghost.lost ? "The second car (" + $("legGhost").textContent + ") left the drift."
      : (!main.lost && (da < 10 || da > 40)) ? "Warning: drift angle far from the design range." : "";
    $("note").hidden = !note; $("note").textContent = note;
  }

  // ---------- check against Python, run once at load ----------
  function pythonCheck() {
    var c = D.check, car = new S.Car(D, { ctrl: "LQI", integral: true, useEstimate: true }), n = Math.round(c.t[c.t.length - 1] / DT), worst = 0;
    for (var k = 0; k <= n; k++) {
      if (k % 100 === 0) worst = Math.max(worst, Math.abs(Math.atan(car.s[0]) - Math.atan(c.beta[k / 100])) * DEG);
      car.step([S.tb(k * DT >= 1 ? 26 : 23), 12], DT);
    }
    return worst;
  }
  var w = pythonCheck();
  $("footer").textContent = "Check vs Python (LQI angle step, 10 s): max difference " +
    w.toExponential(1) + " deg. Keys: space pause, Enter apply, R reset, C camera, 1 to 5 presets.";
  $("footer").title = $("footer").textContent;
  window.__viewer = { check: w, state: function () { return { t: simT, drift: main.driftDeg(), R: main.R(), lost: main.lost, ghost: ghost ? { drift: ghost.driftDeg(), R: ghost.R(), lost: ghost.lost } : null, applied: applied }; },
                      advance: function (sec) { for (var i = 0; i < sec / DT; i++) stepSim(); } };

  // ---------- main loop ----------
  reset(null);
  var last = performance.now();
  function frame(now) {
    var dtr = Math.min((now - last) / 1000, 0.1); last = now; var dts = 0;
    if (!paused) {
      acc += dtr * speedMul; var n = 0;
      while (acc >= DT && n < 400) { stepSim(); acc -= DT; n++; }
      if (n === 400) acc = 0;
      dts = n * DT;
    }
    scene3d.frame(dtr, dts); GRAPHS.forEach(function (g) { if (g.on) drawGraph(g); }); hud();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
