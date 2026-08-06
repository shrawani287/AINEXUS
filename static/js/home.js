// Home Page Typing Effect, CTA Script & Interactive ML Background Canvas

document.addEventListener('DOMContentLoaded', () => {
  // ================= TYPING ANIMATION =================
  const typingTexts = [
    'See How Machine Learning Learns.',
    'Watch Algorithms Learn in Real Time.',
    'Understand the Black Box.',
    'Experiment. Visualize. Understand.'
  ];
  let textIndex = 0;
  let displayText = '';
  let isDeleting = false;

  function tickTyping() {
    const currentFullText = typingTexts[textIndex];
    const typingElem = document.getElementById('typingText');
    if (!typingElem) return;

    if (!isDeleting && displayText.length < currentFullText.length) {
      displayText = currentFullText.substring(0, displayText.length + 1);
      typingElem.textContent = displayText;
      setTimeout(tickTyping, 50);
    } else if (!isDeleting && displayText.length === currentFullText.length) {
      setTimeout(() => {
        isDeleting = true;
        tickTyping();
      }, 2000);
    } else if (isDeleting && displayText.length > 0) {
      displayText = currentFullText.substring(0, displayText.length - 1);
      typingElem.textContent = displayText;
      setTimeout(tickTyping, 30);
    } else if (isDeleting && displayText.length === 0) {
      isDeleting = false;
      textIndex = (textIndex + 1) % typingTexts.length;
      setTimeout(tickTyping, 200);
    }
  }

  tickTyping();

  // ================= CTA BUTTONS =================
  const heroDatasetBtn = document.getElementById('heroDatasetBtn');
  const startExperimentBtn = document.getElementById('startExperimentBtn');

  if (heroDatasetBtn) {
    heroDatasetBtn.addEventListener('click', () => {
      window.location.href = '/dataset';
    });
  }

  if (startExperimentBtn) {
    startExperimentBtn.addEventListener('click', () => {
      window.location.href = '/dataset';
    });
  }

  // ================= INTERACTIVE ML NEURAL BACKGROUND CANVAS =================
  initMLBackgroundCanvas();
});

function initMLBackgroundCanvas() {
  const canvas = document.getElementById('mlBgCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let width = 0;
  let height = 0;
  let animFrameId = null;

  // Mouse tracking
  const mouse = { x: -1000, y: -1000, active: false };
  const parent = canvas.parentElement;

  if (parent) {
    parent.addEventListener('mousemove', (e) => {
      const rect = canvas.getBoundingClientRect();
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
      mouse.active = true;
    });

    parent.addEventListener('mouseleave', () => {
      mouse.active = false;
    });
  }

  // Color palette matching app theme
  const colors = [
    { r: 6, g: 182, b: 212 },   // Cyan
    { r: 129, g: 140, b: 248 }, // Indigo
    { r: 56, g: 189, b: 248 },  // Sky
    { r: 168, g: 85, b: 247 }   // Violet
  ];

  let nodes = [];
  let signals = [];

  function resize() {
    if (!parent) return;
    width = canvas.width = parent.offsetWidth;
    height = canvas.height = parent.offsetHeight;
    createNodes();
  }

  function createNodes() {
    nodes = [];
    // Number of nodes based on screen size (min 35, max 70)
    const count = Math.max(35, Math.min(70, Math.floor((width * height) / 18000)));

    for (let i = 0; i < count; i++) {
      const color = colors[Math.floor(Math.random() * colors.length)];
      nodes.push({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.7,
        vy: (Math.random() - 0.5) * 0.7,
        radius: Math.random() * 2 + 1.5,
        color: color,
        pulse: Math.random() * Math.PI * 2,
        pulseSpeed: 0.02 + Math.random() * 0.02
      });
    }

    // Initialize neural signal pulses traveling between nodes
    signals = [];
    for (let s = 0; s < 12; s++) {
      signals.push(createSignal());
    }
  }

  function createSignal() {
    const fromIdx = Math.floor(Math.random() * nodes.length);
    return {
      from: fromIdx,
      to: (fromIdx + 1 + Math.floor(Math.random() * (nodes.length - 1))) % nodes.length,
      progress: Math.random(),
      speed: 0.005 + Math.random() * 0.008,
      color: colors[Math.floor(Math.random() * colors.length)]
    };
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);

    // 1. Update and draw nodes
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];

      // Movement
      n.x += n.vx;
      n.y += n.vy;

      // Wrap boundaries
      if (n.x < -10) n.x = width + 10;
      if (n.x > width + 10) n.x = -10;
      if (n.y < -10) n.y = height + 10;
      if (n.y > height + 10) n.y = -10;

      // Mouse subtle magnetic attraction
      if (mouse.active) {
        const dx = mouse.x - n.x;
        const dy = mouse.y - n.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 180) {
          const force = (180 - dist) / 180;
          n.x += (dx / dist) * force * 0.5;
          n.y += (dy / dist) * force * 0.5;
        }
      }

      // Pulsing node glow
      n.pulse += n.pulseSpeed;
      const currentRadius = n.radius + Math.sin(n.pulse) * 0.8;

      // Draw node dot
      ctx.beginPath();
      ctx.arc(n.x, n.y, Math.max(1, currentRadius), 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${n.color.r}, ${n.color.g}, ${n.color.b}, 0.75)`;
      ctx.fill();

      // Soft glow
      ctx.beginPath();
      ctx.arc(n.x, n.y, currentRadius * 2.5, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${n.color.r}, ${n.color.g}, ${n.color.b}, 0.12)`;
      ctx.fill();
    }

    // 2. Draw connections between nearby nodes
    const maxDist = 130;
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const n1 = nodes[i];
        const n2 = nodes[j];
        const dx = n2.x - n1.x;
        const dy = n2.y - n1.y;
        const dist = Math.sqrt(dx * dx + dy * dy);

        if (dist < maxDist) {
          const alpha = (1 - dist / maxDist) * 0.22;
          ctx.beginPath();
          ctx.moveTo(n1.x, n1.y);
          ctx.lineTo(n2.x, n2.y);
          ctx.strokeStyle = `rgba(${n1.color.r}, ${n1.color.g}, ${n1.color.b}, ${alpha})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }

      // Mouse interactive connection lines
      if (mouse.active) {
        const mdx = mouse.x - nodes[i].x;
        const mdy = mouse.y - nodes[i].y;
        const mdist = Math.sqrt(mdx * mdx + mdy * mdy);
        if (mdist < 160) {
          const mAlpha = (1 - mdist / 160) * 0.45;
          ctx.beginPath();
          ctx.moveTo(nodes[i].x, nodes[i].y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.strokeStyle = `rgba(6, 182, 212, ${mAlpha})`;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
    }

    // 3. Draw Traveling Neural Signals (Data Packets)
    for (let s = 0; s < signals.length; s++) {
      const sig = signals[s];
      const n1 = nodes[sig.from];
      const n2 = nodes[sig.to];

      if (n1 && n2) {
        sig.progress += sig.speed;
        if (sig.progress >= 1) {
          signals[s] = createSignal();
          continue;
        }

        const sx = n1.x + (n2.x - n1.x) * sig.progress;
        const sy = n1.y + (n2.y - n1.y) * sig.progress;

        // Draw glowing signal packet
        ctx.beginPath();
        ctx.arc(sx, sy, 2, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${sig.color.r}, ${sig.color.g}, ${sig.color.b}, 0.9)`;
        ctx.shadowColor = `rgba(${sig.color.r}, ${sig.color.g}, ${sig.color.b}, 0.9)`;
        ctx.shadowBlur = 6;
        ctx.fill();
        ctx.shadowBlur = 0; // reset
      }
    }

    animFrameId = requestAnimationFrame(draw);
  }

  window.addEventListener('resize', resize);
  resize();
  draw();
}

