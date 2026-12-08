import * as esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const srcDir = path.join(__dirname, 'src');
const distDir = path.join(__dirname, '..', 'dist');

const result = await esbuild.build({
  entryPoints: [path.join(srcDir, 'app.ts')],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2022'],
  minify: true,
  write: false,
});

const js = result.outputFiles[0].text.replace(/<\/script>/gi, '<\\/script>');
const css = fs.readFileSync(path.join(srcDir, 'styles.css'), 'utf8').replace(/<\/style>/gi, '<\\/style>');
const template = fs.readFileSync(path.join(srcDir, 'index.html'), 'utf8');

const html = template
  .replace('/*INLINE_CSS*/', () => css)
  .replace('/*INLINE_JS*/', () => js);

fs.mkdirSync(distDir, { recursive: true });
const outPath = path.join(distDir, 'app.html');
fs.writeFileSync(outPath, html, 'utf8');
const bytes = Buffer.byteLength(html, 'utf8');
console.log(`Built ${outPath} (${bytes} bytes)`);
