# learnllm

A small character-level transformer, trained on eight short exchanges and served as a static browser app. The source repository is private; the public `learnllm-demo` repository contains only the production build and license.

## Setup and run

Use Node.js 22.22.0 with Corepack, then install the locked dependencies:

```sh
corepack pnpm install --frozen-lockfile
corepack pnpm dev
```

Open the local URL printed by Vite. Inference and training run in the browser; the pretrained weights are bundled inline in the JavaScript, with no separate model download.

## Gate and checks

Run these separately before a release:

```sh
corepack pnpm typecheck
corepack pnpm test
corepack pnpm build
corepack pnpm test:browser
corepack pnpm pretrain
```

Install Chromium once before the browser checks on a fresh machine:

```sh
corepack pnpm exec playwright install chromium
```

`pretrain` verifies the recorded training gate. To regenerate the checked-in model artifact, run `corepack pnpm pretrain:artifact` and review `src/pretrained-model.json`.

## Build and size

`corepack pnpm build` writes the static site to `dist/`, includes the project MIT license and a generated `THIRD_PARTY_LICENSES.md`, disables source maps, and uses relative asset URLs so the same build works at `/learnllm-demo/`. The trained model JSON is compiled into the JavaScript bundle rather than shipped as a separate request.

Current model measurements (uncompressed): `src/pretrained-model.json` is 299,586 bytes; the model has 8,738 Float64 parameters (69,904 bytes in packed binary form). The selected full trace uses 46 unique Float64 buffers and 245,888 bytes for the 17-token startup `hello` prediction, and 46 buffers and 2,461,280 bytes at the 64-token context limit. Measure the current files and trace after building:

```sh
corepack pnpm build
node scripts/measure-trace-memory.mjs
```

The trace measurement counts unique backing `ArrayBuffer`s reachable from the forward trace and the inspector's temperature softmax. It excludes model parameters, generation history and the compact attention rows stored with each prediction. The script also reports exact production JavaScript bundle byte sizes for the current build.

## Live check

The retained Playwright check opens the supplied Pages URL directly at `/learnllm-demo/`, confirms the model rendered and base-relative JS/CSS assets loaded, sends `hello`, steps through `hi!` and its newline, and fails on browser errors:

```sh
node scripts/check-live-demo.mjs https://finnskyyy.github.io/learnllm-demo/
```

To reproduce the same subpath check locally after building, copy the output beneath that path and serve the containing directory:

```sh
mkdir -p /tmp/learnllm-pages/learnllm-demo
cp -R dist/. /tmp/learnllm-pages/learnllm-demo/
cd /tmp/learnllm-pages
python3 -m http.server 4213 --bind 127.0.0.1
```

In a second terminal, run:

```sh
node scripts/check-live-demo.mjs http://127.0.0.1:4213/learnllm-demo/
```

## Publish the build-only demo

Keep source changes in private `Finnskyyy/learnllm`. To publish, build the accepted `integration/issue-1` source branch, then replace the contents of the public `Finnskyyy/learnllm-demo` `main` checkout with `dist/` and commit only those generated files:

```sh
git clone --branch integration/issue-1 git@github.com:Finnskyyy/learnllm.git
cd learnllm
corepack pnpm install --frozen-lockfile
corepack pnpm build
git clone --branch main git@github.com:Finnskyyy/learnllm-demo.git ../learnllm-demo
cd ../learnllm-demo
rsync -a --delete --exclude='.git/' ../learnllm/dist/ ./
git add -A
git commit -m "Publish learnllm demo build"
git push origin main
```

GitHub Pages serves the public repository's `main` root at `https://finnskyyy.github.io/learnllm-demo/`. The public repository contains only generated site files and license notices; never copy source, tests, lockfiles, or build tooling there.

## Optional full worker acceptance

In the built app, open **Explore continuous training** and select **Start Adam training**. Confirm that the first snapshot is step 0, the worker continues through step 20 and reports **Training complete · 2000 steps**, and the timeline contains **101 snapshots · every 20 steps plus the final state**. Set the snapshot slider to 0, 1, and 100 to inspect steps 0, 20, and 2000; verify that the loss and weight gradients update while the attention view remains on `user: hello / bot:`. The final snapshot is the 2000-step state.

## License

The source and generated app are MIT-licensed. Dependencies are subject to their own licenses; this application is not published as an npm package.
