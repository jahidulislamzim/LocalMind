<div align="center">

<img src="assets/favicon.svg" width="72" height="72" alt="LocalMind logo">

# LocalMind

**Use Claude Code with a free Google Colab GPU.**

One Colab cell starts a Qwen 3.5 model and gives you a private web address.<br>
Point Claude Code at it from Windows, macOS or Linux. No paid API needed.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jahidulislamzim/LocalMind/blob/main/localmind.ipynb)
[![Website](https://img.shields.io/badge/Website-LocalMind-2F5BEA?style=flat-square)](https://jahidulislamzim.github.io/LocalMind/)
[![Made by](https://img.shields.io/badge/Made%20by-Jahidul%20Islam%20Zim-18232F?style=flat-square)](https://github.com/jahidulislamzim)
![Platforms](https://img.shields.io/badge/Windows%20%7C%20macOS%20%7C%20Linux-supported-1D7A4F?style=flat-square)

**[Website](https://jahidulislamzim.github.io/LocalMind/)** &nbsp;·&nbsp; **[Quick start](#quick-start)** &nbsp;·&nbsp; **[Troubleshooting](#troubleshooting)** &nbsp;·&nbsp; **[Credits](#credits)**

</div>

---

## Contents

- [How it works](#how-it-works)
- [What you need](#what-you-need)
- [Quick start](#quick-start)
- [Connect your computer](#connect-your-computer)
- [Permanent setup](#permanent-setup)
- [What the script does](#what-the-script-does)
- [GPU or CPU](#gpu-or-cpu)
- [Settings](#settings)
- [Fixed URL (optional)](#fixed-url-optional)
- [Helper commands](#helper-commands)
- [Troubleshooting](#troubleshooting)
- [Safety](#safety)
- [Project files](#project-files)
- [Publish the website on GitHub Pages](#publish-the-website-on-github-pages)
- [Credits](#credits)

---

## How it works

```mermaid
flowchart LR
    A[Your computer<br/>Claude Code] -->|HTTPS| B[Cloudflare<br/>tunnel]
    B --> C[Gateway<br/>checks every reply]
    C --> D[Ollama<br/>Qwen 3.5]
    D --> E[GPU<br/>or RAM without a GPU]
```

1. Claude Code sends a request to your private web address.
2. Cloudflare passes it to Colab through a secure tunnel.
3. The gateway speaks the Anthropic Messages API, so Claude Code understands it.
4. Ollama runs the Qwen 3.5 model on the GPU (or in RAM when there is no GPU).
5. Before the answer goes back, the gateway checks it and fixes common mistakes.

---

## What you need

- A Google account (for Colab and Google Drive)
- [Claude Code](https://code.claude.com/docs) on your computer
- **Windows only:** [Git for Windows](https://git-scm.com/downloads/win), so Claude Code has Git Bash

---

## Quick start

1. **Open the notebook.** Click the **Open in Colab** button above. You can also make a new notebook and paste `localmind.py` into one cell.
2. **Choose a GPU.** In Colab: **Runtime → Change runtime type → T4 GPU**. No GPU available? The script still works on the CPU, only slower.
3. **Run the cell.** Allow Google Drive access when Colab asks. Drive keeps the model and your key, so the next start is fast.
4. **Wait for "Ready".** Each step shows one line with a spinner. When all lines show ✔, a green **Ready** box shows your web address and API key.
5. **Connect Claude Code.** Copy the one line for your terminal from the Ready box, paste it and press Enter.

| | First start | Next starts (Drive on) |
|---|---|---|
| Time | about 5 minutes | about 1 minute |

---

## Connect your computer

The Ready box shows these lines with your real address and key. Replace `<ENDPOINT>` and `<API-KEY>` if you type them yourself.

**macOS / Linux** (Terminal, zsh or bash)

```bash
eval "$(curl -fsSL '<ENDPOINT>/connect/sh?key=<API-KEY>')" && claude
```

**Windows PowerShell**

```powershell
irm '<ENDPOINT>/connect/ps1?key=<API-KEY>' | iex; claude
```

**Windows CMD**

```bat
curl -fsSL "<ENDPOINT>/connect/cmd?key=<API-KEY>" -o "%TEMP%\localmind.cmd" && call "%TEMP%\localmind.cmd" && claude
```

These lines set the settings for **this one terminal window only**. Close the window and they are gone.

---

## Permanent setup

Claude Code can also read its settings from a file, so you never type them again. This is best with a [fixed URL](#fixed-url-optional), because the free URL changes on every run.

1. In the Ready box, open **Permanent setup (~/.claude/settings.json)** and copy the JSON.
2. Add it to this file:
   - **macOS / Linux:** `~/.claude/settings.json`
   - **Windows:** `%USERPROFILE%\.claude\settings.json`
3. Run `claude`.

If the file already has content, add only the `env` part. Do not replace the whole file.

Example for a GPU with 65,536 context:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "<ENDPOINT>",
    "ANTHROPIC_AUTH_TOKEN": "<API-KEY>",
    "ANTHROPIC_MODEL": "claude-sonnet-4-5-20250929",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-sonnet-4-5-20250929",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16384",
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "100000",
    "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "39",
    "API_TIMEOUT_MS": "1800000",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  }
}
```

The last numbers depend on your context size. The website's builder and the Ready box calculate them for you.

---

## What the script does

| Feature | What it means for you |
|---|---|
| **Saves to Google Drive** | The model, Ollama, your API key and the best context size stay in Drive. Later starts skip the downloads. |
| **Picks GPU or CPU by itself** | With a GPU it uses the 9B model. Without one it uses the 4B model in system RAM. |
| **Fills the memory** | It tests context sizes and keeps the largest one that fits fully in GPU memory, or in free RAM. |
| **Works on every OS** | It detects Windows, macOS or Linux on each request and gives the model the right shell rules. |
| **Checks shell commands** | Every Bash command is checked with `bash -n` first. A broken command goes back to the model to fix. |
| **Repairs tool calls** | When the model writes a tool call as plain text, the gateway turns it into a real one. |
| **Keeps files in your project** | Paths like `/Downloads/site` are moved inside your working folder. |
| **Manages context** | Claude Code is told to summarize old messages before the local context is full. |
| **Restarts itself** | A watchdog restarts Ollama, the gateway or the tunnel if one of them stops. |
| **Clean console** | One live line per setup step, and a clear red box if something fails. |

---

## GPU or CPU

The script chooses for you. This is what to expect on Colab:

| | T4 GPU | CPU only |
|---|---|---|
| Model | Qwen 3.5 9B | Qwen 3.5 4B |
| Memory used | GPU memory (15 GB) | System RAM (about 12 GB) |
| Context | up to 131K tokens | about 49K–65K tokens |
| Speed | about 40–60 tokens/s | about 3–8 tokens/s |
| First Claude Code reply | a few seconds | several minutes |

On CPU the first request is slow because Claude Code sends a long starting prompt. Later requests reuse that work and are faster. All numbers are estimates.

---

## Settings

All settings are at the top of `localmind.py`, in the **CONFIG** part. The defaults work for most people.

| Setting | Default | What it changes |
|---|---|---|
| `PROFILE` | `"balanced"` | `"fast"` = 4B model, about 2× faster. `"balanced"` = 9B, better answers. |
| `USE_DRIVE` | `True` | Saves files to Google Drive so later starts are fast. |
| `KV_CACHE_TYPE` | `"f16"` | `"q8_0"` uses half the memory, so a larger context fits. |
| `MAX_CONTEXT` | `131072` | The largest context the script will try. |
| `REFIT_CONTEXT` | `False` | `True` tests the context sizes again (for example after changing the model). |
| `UPDATE_MODEL` | `False` | `True` checks Ollama for a newer build of the model. |
| `UPDATE_RUNTIME` | `False` | `True` installs the newest Ollama and updates the Drive copy. |
| `THINKING` | `False` | `True` gives deeper reasoning, but replies are much slower. |
| `CPU_PROFILE` | `"fast"` | Model used without a GPU. `None` keeps the `PROFILE` model. |
| `RAM_RESERVE_GB` | `1.5` | RAM kept free in CPU mode so Colab stays stable. |
| `API_KEY` | `""` | Your own key. Empty = the key saved in Drive, or a new random one. |
| `CF_TUNNEL_TOKEN` | `""` | Token for a fixed URL. See below. |
| `PUBLIC_HOSTNAME` | `""` | Your fixed hostname, for example `claude.yourdomain.com`. |

---

## Fixed URL (optional)

The free address (`*.trycloudflare.com`) changes every time you run the cell. With a free Cloudflare account and your own domain, you can keep one address forever.

1. In the Cloudflare dashboard, open **Zero Trust → Networks → Tunnels** and create a tunnel.
2. Add a public hostname, for example `claude.yourdomain.com`, with the service `http://localhost:8000`.
3. Copy the tunnel token. In Colab, open the key icon (**Secrets**) and add `CF_TUNNEL_TOKEN` and `PUBLIC_HOSTNAME`.
4. Run the cell again. The Ready box now says **fixed URL**. Do the [permanent setup](#permanent-setup) once and you are done.

Cloudflare can change its menu names. If a name looks different, look for the tunnels page under Zero Trust.

---

## Helper commands

After setup, type these in a new Colab cell:

| Command | What it does |
|---|---|
| `status()` | Shows requests, repairs, fixes, the loaded model and memory in use. |
| `logs()` | Shows the last 30 lines of the gateway log. `logs(100)` shows more. |
| `restart_tunnel()` | Starts a new tunnel and shows the Ready box again. |
| `backup_now()` | Copies the model and Ollama to Google Drive now. |
| `show_banner()` | Shows the Ready box with your connect commands again. |

---

## Troubleshooting

<details>
<summary><b>Claude Code says the API key is invalid (401)</b></summary>

The key in your terminal does not match the key in Colab. Copy the connect line from the Ready box again and run it.
</details>

<details>
<summary><b>It worked yesterday, but now it cannot connect</b></summary>

The free URL changes on every run. Run the new connect line from the Ready box, or set up a [fixed URL](#fixed-url-optional).
</details>

<details>
<summary><b>The first reply takes very long</b></summary>

In CPU mode this is normal: the first prompt can take several minutes. For normal speed, choose a T4 GPU runtime.
</details>

<details>
<summary><b>"Load model" says "partly on CPU"</b></summary>

The model does not fit fully in GPU memory. Set `PROFILE = "fast"` or `KV_CACHE_TYPE = "q8_0"` and run the cell again.
</details>

<details>
<summary><b>"Storage" says Drive is not mounted</b></summary>

Run the cell again and allow Drive access in the popup. Without Drive, everything downloads again on each start and the API key changes.
</details>

<details>
<summary><b>"Ollama server" asks for version 0.14 or newer</b></summary>

Set `UPDATE_RUNTIME = True`, run the cell once, then set it back to `False`.
</details>

<details>
<summary><b>Colab disconnected</b></summary>

Free Colab sessions stop after some time or when the tab is idle. Run the cell again. With Drive on, restarting takes about one minute.
</details>

<details>
<summary><b>A shell command failed on Windows</b></summary>

The gateway checks every Bash command and fixes common Windows mistakes. If a command still fails, the model sees the error and tries again. Make sure [Git for Windows](https://git-scm.com/downloads/win) is installed.
</details>

---

## Safety

- Your API key works like a password. Anyone with your URL and key can use your Colab model.
- The connect lines contain your key. Do not post them or share screenshots of them.
- Need a new key? Delete `state.json` in the `LocalMind` folder in Google Drive and run the cell again.
- Follow the Google Colab and Cloudflare terms of use.

---

## Project files

```
LocalMind/
├── localmind.py                 The full script (paste into one Colab cell)
├── localmind.ipynb              The same script as a Colab notebook
├── index.html                   Website: setup guide and command builder
├── assets/
│   ├── css/style.css            Website styles
│   ├── js/main.js               Website script (tabs, builder, copy buttons)
│   └── favicon.svg              Website icon
├── .nojekyll                    Tells GitHub Pages to serve the files as they are
└── README.md                    This file
```

---

## Publish the website on GitHub Pages

1. Upload all files in this folder to the root of the `LocalMind` repository.
2. On GitHub, open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, pick `main` and `/ (root)`, then click **Save**.
4. After about one minute, the site is live at **https://jahidulislamzim.github.io/LocalMind/**.

All links (GitHub, Colab, website) already point to `jahidulislamzim/LocalMind`. To use another repository, change `REPO` at the top of `assets/js/main.js`.

---

## Credits

<table>
  <tr>
    <td width="96" valign="top">
      <a href="https://github.com/jahidulislamzim"><img src="https://github.com/jahidulislamzim.png?size=160" width="80" height="80" alt="Jahidul Islam Zim"></a>
    </td>
    <td valign="top">
      <b>Jahidul Islam Zim</b><br>
      Creator and maintainer of LocalMind<br>
      Software Engineer · UI &amp; UX Designer · MERN Stack Developer<br><br>
      <a href="https://github.com/jahidulislamzim">GitHub</a> &nbsp;·&nbsp;
      <a href="https://jahidulislamzim.vercel.app">Portfolio</a> &nbsp;·&nbsp;
      <a href="https://www.linkedin.com/in/jahidulislamzim/">LinkedIn</a>
    </td>
  </tr>
</table>

**Built with these open tools and services**

| Project | Used for |
|---|---|
| [Ollama](https://ollama.com) | Runs the model and serves the Anthropic-compatible API |
| [Qwen 3.5](https://huggingface.co/Qwen) by the Qwen team (Alibaba Cloud) | The language model |
| [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) | The secure public web address |
| [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://www.uvicorn.org), [HTTPX](https://www.python-httpx.org) | The gateway server |
| [Google Colab](https://colab.research.google.com) | Free GPU and CPU runtime |
| [Schibsted Grotesk](https://fonts.google.com/specimen/Schibsted+Grotesk), [IBM Plex Mono](https://fonts.google.com/specimen/IBM+Plex+Mono) | Website fonts |

Found a bug or have an idea? [Open an issue](https://github.com/jahidulislamzim/LocalMind/issues). Stars are welcome. ⭐

---

## Disclaimer

LocalMind is a community project. It is not made by or affiliated with Anthropic, Google, Alibaba (Qwen), Ollama or Cloudflare. "Claude" and "Claude Code" are trademarks of Anthropic.
