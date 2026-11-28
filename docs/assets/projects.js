const list = document.querySelector('#project-list');
const empty = document.querySelector('#project-empty');
if (list && empty) {
  try {
    const base = new URL('../projects/', import.meta.url);
    const response = await fetch(new URL('data.json', base), {cache:'no-store'});
    if (!response.ok) throw new Error('Project list unavailable');
    const entries = await response.json();
    if (!Array.isArray(entries)) throw new Error('Invalid project list');
    const cards = document.createDocumentFragment();
    for (const {slug,title,summary} of entries) {
      if (typeof slug !== 'string' || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug) ||
          typeof title !== 'string' || !title.trim() || typeof summary !== 'string') continue;
      const li = document.createElement('li');
      const link = document.createElement('a');
      link.href = new URL(slug + '.html', base).href;
      const name = document.createElement('strong');
      name.textContent = title;
      const description = document.createElement('small');
      description.textContent = summary;
      link.append(name, description);
      li.append(link);
      cards.append(li);
    }
    if (cards.childElementCount) {
      list.replaceChildren(cards);
      list.hidden = false;
      empty.hidden = true;
    }
  } catch {
    // Keep the static empty state when the project index is unavailable.
  }
}
