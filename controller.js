// Keep the disclosure label in sync with its native, keyboard-accessible state.
const projects = document.querySelector('.more-projects');
if (projects) projects.addEventListener('toggle', () => {
  projects.querySelector('summary b').textContent = projects.open ? '−' : '+';
});
