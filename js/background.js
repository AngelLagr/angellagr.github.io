// Calm living background: a sparse field of tiny leaves that drift in slow,
// random orientations and gently align toward the cursor, plus a few slow falling leaves.
(() => {
  const canvas = document.createElement('canvas');
  canvas.id = 'bg-canvas';
  // Inline so the canvas stays fixed/behind everything even if a stale stylesheet is cached
  canvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;';
  document.body.prepend(canvas);
  const ctx = canvas.getContext('2d', { alpha: false });
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const SPACING = 64, RADIUS = 280;
  let w, h, dpr, field = [], leaves = [];
  const mouse = { x: -9999, y: -9999, active: false };
  let bg = '#171717', light = false, tick = 0, rgb = '125,167,132';

  const rand = (a, b) => a + Math.random() * (b - a);

  function readTheme() {
    bg = getComputedStyle(document.documentElement).getPropertyValue('--bg-primary').trim() || '#171717';
    const c = bg.replace('#', '');
    const n = parseInt(c.length === 3 ? c.replace(/./g, '$&$&') : c.slice(0, 6), 16);
    light = ((n >> 16) * 299 + ((n >> 8) & 255) * 587 + (n & 255) * 114) / 1000 > 128;
    rgb = light ? '70,120,76' : '125,167,132';
  }

  function makeLeaf(anywhere) {
    return {
      x: rand(0, w), y: anywhere ? rand(0, h) : -30,
      vx: 0, vy: rand(0.12, 0.28),
      size: rand(7, 12), rot: rand(0, 6.28), vr: rand(-0.004, 0.004),
      sway: rand(0, 6.28), alpha: rand(0.06, 0.11),
    };
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = window.innerWidth; h = window.innerHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    field = [];
    for (let y = SPACING / 2; y < h; y += SPACING) {
      for (let x = SPACING / 2; x < w; x += SPACING) {
        field.push({
          x: x + rand(-14, 14), y: y + rand(-14, 14),
          a: rand(0, 6.28), ph: rand(0, 6.28), s: rand(0.8, 1.2),
        });
      }
    }
    leaves = Array.from({ length: Math.max(5, Math.floor((w * h) / 150000)) }, () => makeLeaf(true));
  }

  // Pre-rendered sprites: drawing a bitmap is far cheaper than stroking bezier paths each frame.
  const SPR = 32; // sprite box in px, leaf half-height = 12 => scale = size / 12
  let outline, solid;
  function buildSprites() {
    const make = fill => {
      const c = document.createElement('canvas');
      c.width = c.height = SPR * 2;
      const g = c.getContext('2d');
      g.translate(SPR, SPR);
      g.scale(2, 2);
      const s = 12;
      g.beginPath();
      g.moveTo(0, -s);
      g.bezierCurveTo(s * 0.7, -s * 0.4, s * 0.55, s * 0.5, 0, s);
      g.bezierCurveTo(-s * 0.55, s * 0.5, -s * 0.7, -s * 0.4, 0, -s);
      g.lineWidth = 1.6;
      g.strokeStyle = g.fillStyle = `rgb(${rgb})`;
      if (fill) g.fill();
      else { g.stroke(); g.beginPath(); g.moveTo(0, -s); g.lineTo(0, s); g.stroke(); }
      return c;
    };
    outline = make(false);
    solid = make(true);
  }

  function drawSprite(img, x, y, rot, size, alpha) {
    const k = (size / 24) * dpr; // leaf half-height is 24px in the sprite bitmap
    const c = Math.cos(rot) * k, s = Math.sin(rot) * k;
    ctx.setTransform(c, s, -s, c, x * dpr, y * dpr);
    ctx.globalAlpha = alpha;
    ctx.drawImage(img, -SPR, -SPR);
  }

  const diff = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));

  function frame(t) {
    if (tick++ % 60 === 0) {
      const prev = rgb;
      readTheme();
      if (rgb !== prev || !outline) buildSprites();
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    for (const p of field) {
      // slow idle orientation
      const idle = p.a + Math.sin(t / 5000 + p.ph) * 0.6;
      let angle = idle, near = 0;
      if (mouse.active) {
        const dx = mouse.x - p.x, dy = mouse.y - p.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < RADIUS * RADIUS) {
          near = 1 - Math.sqrt(d2) / RADIUS;
          // ease toward pointing at the cursor
          const target = Math.atan2(dy, dx) + Math.PI / 2;
          angle = idle + diff(idle, target) * near * near;
        }
      }
      drawSprite(outline, p.x, p.y, angle, 5 * p.s, 0.045 + near * 0.08);
    }

    for (let i = 0; i < leaves.length; i++) {
      const l = leaves[i];
      l.sway += 0.006;
      l.vx = Math.sin(l.sway) * 0.2;
      if (mouse.active) {
        const dx = l.x - mouse.x, dy = l.y - mouse.y, d = Math.hypot(dx, dy);
        if (d < 160 && d > 1) { l.x += (dx / d) * (1 - d / 160) * 0.5; l.y += (dy / d) * (1 - d / 160) * 0.5; }
      }
      l.x += l.vx; l.y += l.vy; l.rot += l.vr + l.vx * 0.01;
      if (l.y > h + 30) { leaves[i] = makeLeaf(false); continue; }
      drawSprite(solid, l.x, l.y, l.rot, l.size, l.alpha);
    }

    if (!reduceMotion) requestAnimationFrame(frame);
  }

  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(resize, 150); });
  window.addEventListener('mousemove', e => { mouse.x = e.clientX; mouse.y = e.clientY; mouse.active = true; }, { passive: true });
  document.addEventListener('mouseleave', () => (mouse.active = false));

  readTheme();
  buildSprites();
  resize();
  requestAnimationFrame(frame);
})();
