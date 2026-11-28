# My Portfolio

The first version intentionally has no published entries. Serve the `docs/` directory as the GitHub Pages source; every site link works under a project subpath such as /my-portfolio/.

After Dylan approves an entry:

1. Copy source/project-detail.html.txt to docs/projects/SLUG.html, then replace every double-brace field with reviewed content. Use lowercase letters, numbers and separating hyphens in SLUG.
2. Add an object with keys slug, title and summary to the array in docs/projects/data.json. The homepage automatically links to the separate static page and displays the summary as text.
3. Test the new listing and detail page before publishing. Keep the template out of navigation; it is only an authoring reference.

The initial public file list is .nojekyll, index.html, assets/mark.svg, assets/sky.svg, assets/site.css, assets/projects.js and projects/data.json. The optional source template and README can remain source-only.
