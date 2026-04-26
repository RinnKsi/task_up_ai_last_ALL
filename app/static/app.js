/* TaskUP AI — theme + ambient background */

(function () {
  var ROOT = document.documentElement;
  var KEY = "st_theme";
  var FONT_KEY = "st_font_scale";
  var SUPPORTED = new Set(["light", "dark"]);

  var resolve = function (value) {
    return SUPPORTED.has(value) ? value : "light";
  };

  var apply = function (value) {
    var resolved = resolve(value);
    ROOT.setAttribute("data-theme", resolved);
    ROOT.setAttribute("data-theme-pref", value);
  };

  var initial = function () {
    var serverPref = ROOT.getAttribute("data-server-theme") || "light";
    var localPref = localStorage.getItem(KEY);
    if (localPref && SUPPORTED.has(localPref)) { apply(localPref); return; }
    if (SUPPORTED.has(serverPref)) { apply(serverPref); return; }
    apply("light");
  };

  var applyFontScale = function (scaleRaw) {
    var scale = Math.max(0.85, Math.min(1.35, Number(scaleRaw || 1)));
    ROOT.style.setProperty("--user-font-scale", String(scale));
  };

  initial();
  applyFontScale(localStorage.getItem(FONT_KEY) || 1);

  window.SmartTrackerTheme = {
    set: function (value) {
      if (!SUPPORTED.has(value)) return;
      localStorage.setItem(KEY, value);
      apply(value);
    },
    cycle: function () {
      var current = ROOT.getAttribute("data-theme-pref") || "light";
      var order = ["light", "dark"];
      var next = order[(order.indexOf(current) + 1) % order.length];
      this.set(next);
      return next;
    },
    current: function () {
      return {
        pref: ROOT.getAttribute("data-theme-pref") || "light",
        resolved: ROOT.getAttribute("data-theme") || "light",
      };
    },
    setFontScale: function (scale) {
      applyFontScale(scale);
      localStorage.setItem(FONT_KEY, String(Math.max(0.85, Math.min(1.35, Number(scale || 1)))));
    },
    getFontScale: function () {
      return Number(localStorage.getItem(FONT_KEY) || 1);
    },
  };

  document.addEventListener("DOMContentLoaded", function () {
    var btn = document.getElementById("theme-quick-toggle");
    if (!btn) return;
    var renderLabel = function () {
      var st = window.SmartTrackerTheme.current();
      var labels = { light: "Светлая", dark: "Тёмная" };
      var icons = { light: "☀", dark: "☾" };
      btn.textContent = (icons[st.pref] || "✦") + " " + (labels[st.pref] || "Тема");
      btn.setAttribute("title", "Сейчас: " + (labels[st.resolved] || st.resolved));
    };
    renderLabel();
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      window.SmartTrackerTheme.cycle();
      renderLabel();
    });
  });
})();

/* --- Ambient canvas background --- */

(function () {
  var canvas = document.getElementById("ambient-canvas");
  if (!canvas || !canvas.getContext) return;

  var ctx = canvas.getContext("2d");
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var t0 = performance.now();

  var blobs = [
    { bx: 0.14, by: 0.32, br: 0.52, ax: 1, ay: 0.65, spd: 0.085 },
    { bx: 0.82, by: 0.48, br: 0.46, ax: -0.75, ay: 0.55, spd: 0.068 },
    { bx: 0.42, by: 0.82, br: 0.4, ax: 0.55, ay: -0.85, spd: 0.075 },
  ];

  var W = 0, H = 0, dpr = 1;

  function syncSize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = window.innerWidth;
    H = window.innerHeight;
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
    canvas.style.width = W + "px";
    canvas.style.height = H + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function drawBlobs(timeFactor) {
    ctx.clearRect(0, 0, W, H);
    blobs.forEach(function (b, i) {
      var ox = Math.sin(timeFactor * b.spd * 2 + i) * b.ax * 0.042 * W;
      var oy = Math.cos(timeFactor * b.spd * 1.65 + i * 0.75) * b.ay * 0.042 * H;
      var cx = b.bx * W + ox;
      var cy = b.by * H + oy;
      var rad = Math.min(W, H) * b.br;
      var g = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
      var hue = 232 + i * 20;
      g.addColorStop(0, "hsla(" + hue + ", 70%, 55%, 0.14)");
      g.addColorStop(0.42, "hsla(" + hue + ", 65%, 50%, 0.055)");
      g.addColorStop(1, "transparent");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
    });
  }

  syncSize();
  window.addEventListener("resize", function () {
    syncSize();
    if (reduced) drawBlobs(0);
  }, { passive: true });

  if (reduced) {
    drawBlobs(0);
  } else {
    (function tick(now) {
      drawBlobs((now - t0) * 0.001);
      requestAnimationFrame(tick);
    })(performance.now());
  }
})();
