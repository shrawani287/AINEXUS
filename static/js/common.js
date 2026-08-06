// Shared Navigation & Drawer Script for Inside the Algorithm

document.addEventListener('DOMContentLoaded', () => {
  // Initialize Lucide icons
  if (window.lucide) {
    window.lucide.createIcons();
  }

  const sidebar = document.getElementById('sidebar');
  const sidebarOverlay = document.getElementById('sidebarOverlay');
  const openSidebarBtn = document.getElementById('openSidebarBtn');
  const closeSidebarBtn = document.getElementById('closeSidebarBtn');
  const logoHomeBtn = document.getElementById('logoHomeBtn');

  function openSidebar() {
    if (sidebar) sidebar.classList.remove('-translate-x-full');
    if (sidebarOverlay) sidebarOverlay.classList.remove('hidden');
  }

  function closeSidebar() {
    if (sidebar) sidebar.classList.add('-translate-x-full');
    if (sidebarOverlay) sidebarOverlay.classList.add('hidden');
  }

  if (openSidebarBtn) openSidebarBtn.addEventListener('click', openSidebar);
  if (closeSidebarBtn) closeSidebarBtn.addEventListener('click', closeSidebar);
  if (sidebarOverlay) sidebarOverlay.addEventListener('click', closeSidebar);

  if (logoHomeBtn) {
    logoHomeBtn.addEventListener('click', () => {
      window.location.href = '/index.html';
    });
  }

  // Handle Sidebar Navigation Links
  document.querySelectorAll('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.getAttribute('data-nav-target');
      closeSidebar();
      if (target === 'home') {
        window.location.href = '/index.html';
      } else if (target === 'dataset') {
        window.location.href = '/dataset.html';
      } else if (target === 'training') {
        window.location.href = '/training.html';
      }
    });
  });
});
