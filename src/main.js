import './styles.css';
import tryonView from './tryon/tryonView.js';

const app = document.querySelector('#app');
let current;

function render() {
  const query = new URLSearchParams(location.search);
  const hashQuery = new URLSearchParams(location.hash.split('?')[1]);
  for (const key of hashQuery.keys()) query.set(key, hashQuery.get(key));

  current?.destroy();
  const view = tryonView({ query });
  const host = document.createElement('div');
  host.innerHTML = view.html;
  app.replaceChildren(host);
  current = view.mount(host);
}

window.addEventListener('hashchange', render);
render();
