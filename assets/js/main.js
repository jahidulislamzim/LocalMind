/* ==========================================================================
   LocalMind - site script
   1. Repository links      4. Command builder
   2. Mobile menu           5. Copy buttons
   3. Tabs                  6. Table of contents highlight
   ========================================================================== */

/* GitHub repository (owner/name). All GitHub and Colab links on the page use it. */
const REPO = "jahidulislamzim/LocalMind";
const BRANCH = "main";
const NOTEBOOK = "localmind.ipynb";

/* Must match the model IDs and limits in localmind.py */
const MODEL_ID = "claude-sonnet-4-5-20250929";

(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  /* 1. Repository links ---------------------------------------------------- */
  const repoUrl = `https://github.com/${REPO}`;
  const colabUrl = `https://colab.research.google.com/github/${REPO}/blob/${BRANCH}/${NOTEBOOK}`;
  $$("[data-repo-link]").forEach((a) => { a.href = repoUrl + (a.dataset.repoPath || ""); a.rel = "noopener"; });
  $$("[data-colab-link]").forEach((a) => { a.href = colabUrl; a.target = "_blank"; a.rel = "noopener"; });

  /* 2. Mobile menu ---------------------------------------------------------- */
  const menuBtn = $(".menu-btn");
  const nav = $("#topnav");
  const closeMenu = () => { nav.classList.remove("open"); menuBtn.setAttribute("aria-expanded", "false"); };
  menuBtn.addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(open));
  });
  $$("a", nav).forEach((a) => a.addEventListener("click", closeMenu));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });

  /* 3. Tabs (keyboard: arrow keys, Home, End) ------------------------------- */
  $$("[data-tabs]").forEach((wrap) => {
    const tabs = $$('[role="tab"]', wrap);
    const select = (tab, focus) => {
      tabs.forEach((t) => {
        const on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
      });
      if (focus) tab.focus();
      try { localStorage.setItem("localmind-tab", tab.id); } catch (e) { /* storage unavailable */ }
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => select(tab, false));
      tab.addEventListener("keydown", (e) => {
        const keys = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 };
        if (!(e.key in keys)) return;
        e.preventDefault();
        select(tabs[(keys[e.key] + tabs.length) % tabs.length], true);
      });
    });
    // Open the tab for the visitor's OS, or the tab they used last time.
    let start = null;
    try { start = document.getElementById(localStorage.getItem("localmind-tab") || ""); } catch (e) { /* ignore */ }
    if (!start || !tabs.includes(start)) {
      const isWin = /win/i.test((navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "");
      start = isWin ? $("#tab-ps") : tabs[0];
    }
    select(start, false);
  });

  /* 4. Command builder ------------------------------------------------------- */
  const inUrl = $("#in-url");
  const inKey = $("#in-key");
  const inDevice = $("#in-device");
  const inCtx = $("#in-ctx");
  const msgUrl = $("#msg-url");
  const msgKey = $("#msg-key");
  const out = (name) => $(`[data-out="${name}"]`);

  const URL_PH = "<ENDPOINT>";
  const KEY_PH = "<API-KEY>";

  function cleanUrl(v) {
    v = v.trim().replace(/\/+$/, "");
    if (v && !/^https?:\/\//i.test(v)) v = "https://" + v;
    return v;
  }

  function validate() {
    const url = cleanUrl(inUrl.value);
    const key = inKey.value.trim();
    let urlOk = false;
    let keyOk = false;

    if (!url) {
      msgUrl.textContent = "";
      inUrl.removeAttribute("aria-invalid");
    } else {
      try {
        const u = new URL(url);
        urlOk = u.protocol === "https:" && u.hostname.includes(".");
      } catch (e) { urlOk = false; }
      msgUrl.textContent = urlOk ? "Looks good." : "Paste the full Endpoint, starting with https://";
      msgUrl.className = "field-msg" + (urlOk ? " ok" : "");
      inUrl.setAttribute("aria-invalid", String(!urlOk));
    }

    if (!key) {
      msgKey.textContent = "";
      inKey.removeAttribute("aria-invalid");
    } else {
      keyOk = /^\S{12,}$/.test(key);
      msgKey.textContent = keyOk ? "Looks good." : "The key has no spaces and is at least 12 characters long.";
      msgKey.className = "field-msg" + (keyOk ? " ok" : "");
      inKey.setAttribute("aria-invalid", String(!keyOk));
    }
    return { url: urlOk ? url : "", key: keyOk ? key : "" };
  }

  /* Same formula as client_env_extra() in localmind.py */
  function clientEnv(url, key, device, ctx) {
    const cap = device === "gpu" ? 16384 : 8192;
    const maxOut = Math.min(cap, Math.floor(ctx / 4));
    const trigger = Math.floor((ctx - maxOut - 3000) * 0.85);
    const windowSize = Math.max(100000, Math.min(ctx, 1000000));
    const pct = Math.max(10, Math.min(90, Math.floor((trigger * 100) / windowSize)));
    return {
      ANTHROPIC_BASE_URL: url,
      ANTHROPIC_AUTH_TOKEN: key,
      ANTHROPIC_MODEL: MODEL_ID,
      ANTHROPIC_DEFAULT_HAIKU_MODEL: MODEL_ID,
      CLAUDE_CODE_MAX_OUTPUT_TOKENS: String(maxOut),
      CLAUDE_CODE_AUTO_COMPACT_WINDOW: String(windowSize),
      CLAUDE_AUTOCOMPACT_PCT_OVERRIDE: String(pct),
      API_TIMEOUT_MS: device === "gpu" ? "1800000" : "3600000",
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
    };
  }

  /* Write text into a code block; highlight placeholders the user still has to fill in. */
  function setCode(el, text) {
    el.textContent = "";
    text.split(/(<ENDPOINT>|<API-KEY>)/).forEach((part) => {
      if (part === URL_PH || part === KEY_PH) {
        const span = document.createElement("span");
        span.className = "placeholder";
        span.textContent = part;
        el.appendChild(span);
      } else if (part) {
        el.appendChild(document.createTextNode(part));
      }
    });
  }

  function render() {
    const v = validate();
    const url = v.url || URL_PH;
    const key = v.key || KEY_PH;

    setCode(out("sh"), `eval "$(curl -fsSL '${url}/connect/sh?key=${key}')" && claude`);
    setCode(out("ps"), `irm '${url}/connect/ps1?key=${key}' | iex; claude`);
    setCode(out("cmd"),
      `curl -fsSL "${url}/connect/cmd?key=${key}" -o "%TEMP%\\localmind.cmd" && call "%TEMP%\\localmind.cmd" && claude`);

    const env = clientEnv(url, key, inDevice.value, Number(inCtx.value));
    setCode(out("json"), JSON.stringify({ env }, null, 2));
  }

  [inUrl, inKey].forEach((el) => el.addEventListener("input", render));
  [inDevice, inCtx].forEach((el) => el.addEventListener("change", render));
  render();

  /* 5. Copy buttons ---------------------------------------------------------- */
  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }

  $$(".copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = $("code", btn.parentElement).textContent;
      const hasPlaceholder = text.includes(URL_PH) || text.includes(KEY_PH);
      try {
        await copyText(text);
        btn.textContent = hasPlaceholder ? "Copied, fill in the blanks" : "Copied";
        btn.classList.add("done");
      } catch (e) {
        btn.textContent = "Select and copy";
      }
      setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("done"); }, 2200);
    });
  });

  /* 6. Table of contents highlight ------------------------------------------ */
  const tocLinks = $$(".toc a");
  if ("IntersectionObserver" in window && tocLinks.length) {
    const byId = new Map(tocLinks.map((a) => [a.getAttribute("href").slice(1), a]));
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        tocLinks.forEach((a) => a.classList.remove("active"));
        const link = byId.get(entry.target.id);
        if (link) link.classList.add("active");
      });
    }, { rootMargin: "-30% 0px -60% 0px" });
    byId.forEach((_, id) => { const s = document.getElementById(id); if (s) observer.observe(s); });
  }
})();
