import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import mdx from "@mdx-js/rollup";
import remarkGfm from "remark-gfm";
import remarkFrontmatter from "remark-frontmatter";
import remarkMdxFrontmatter from "remark-mdx-frontmatter";
import path from "node:path";
import fs from "node:fs";

const CONTENT = path.resolve(__dirname, "../../content");

/** virtual:lesson-texts exports the raw text of every lesson (for metadata, search and the tutor). */
function lessonTexts(): Plugin {
  const ID = "virtual:lesson-texts";
  const RID = "\0" + ID;
  const walk = (d: string): string[] =>
    fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : e.name === "index.mdx" ? [path.join(d, e.name)] : []));
  return {
    name: "lesson-texts",
    resolveId: (id) => (id === ID ? RID : null),
    load(id) {
      if (id !== RID) return null;
      const files = walk(CONTENT);
      files.forEach((f) => this.addWatchFile(f));
      const entries = files.map((f) => ({ rel: path.relative(CONTENT, f).split(path.sep).join("/"), text: fs.readFileSync(f, "utf8") }));
      return `export default ${JSON.stringify(entries)};`;
    },
    configureServer(server) {
      server.watcher.add(CONTENT);
      const onAddRemove = (f: string) => {
        if (!path.resolve(f).startsWith(CONTENT) || !f.endsWith("index.mdx")) return;
        const m = server.moduleGraph.getModuleById(RID);
        if (m) server.moduleGraph.invalidateModule(m);
        server.ws.send({ type: "full-reload" });
      };
      server.watcher.on("add", onAddRemove);
      server.watcher.on("unlink", onAddRemove);
    },
    handleHotUpdate({ file, server }) {
      if (file.startsWith(CONTENT.split(path.sep).join("/")) || file.startsWith(CONTENT)) {
        const m = server.moduleGraph.getModuleById(RID);
        if (m) server.moduleGraph.invalidateModule(m);
      }
    },
  };
}

export default defineConfig({
  // relative asset paths, so the build works under a sub-path such as GitHub Pages (/repo-name/)
  base: "./",
  plugins: [
    lessonTexts(),
    {
      enforce: "pre",
      ...mdx({
        include: /\.mdx$/,
        remarkPlugins: [remarkGfm, remarkFrontmatter, [remarkMdxFrontmatter, { name: "frontmatter" }]],
      }),
    },
    react({ include: /\.(jsx|tsx|mdx)$/ }),
  ],
  resolve: { alias: { "@content": CONTENT } },
  server: { fs: { allow: [path.resolve(__dirname, "../..")] } },
  build: { chunkSizeWarningLimit: 1500 },
});
