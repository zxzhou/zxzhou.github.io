// Keep the disclosure label in sync with its native, keyboard-accessible state.
const projects = document.querySelector('.more-projects');
if (projects) projects.addEventListener('toggle', () => {
  projects.querySelector('summary b').textContent = projects.open ? '−' : '+';
});

// Keep links to past reading notes usable when their disclosure starts closed.
function openIssue() {
  const issue = document.getElementById(location.hash.slice(1));
  if (!issue?.matches('details.issue')) return;
  issue.open = true;
  issue.scrollIntoView();
}
window.addEventListener('hashchange', openIssue);
openIssue();
