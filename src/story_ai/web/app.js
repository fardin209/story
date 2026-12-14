/* ==========================================================================
   কথামহল (KothaMahal) — Studio Frontend Controller
   ========================================================================== */

(() => {
  const BN_DIGITS = ["০", "১", "২", "৩", "৪", "৫", "৬", "৭", "৮", "৯"];
  const bnSegmenter =
    typeof Intl !== "undefined" && Intl.Segmenter
      ? new Intl.Segmenter("bn", { granularity: "grapheme" })
      : null;

  function splitGraphemes(str) {
    if (!str) return [];
    if (bnSegmenter) return Array.from(bnSegmenter.segment(str), (s) => s.segment);
    return Array.from(str);
  }

  function toBn(num) {
    return String(num).replace(/\d/g, (d) => BN_DIGITS[Number(d)]);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderStoryHtml(rawText) {
    const clean = (rawText || "").trim();
    if (!clean) return "";
    const blocks = clean.split(/\n{2,}/);
    return blocks
      .map((block) => {
        const trimmed = block.trim();
        if (!trimmed) return "";
        if (trimmed.startsWith("# ")) {
          return `<h1>${escapeHtml(trimmed.slice(2).trim())}</h1>`;
        }
        if (trimmed.startsWith("## ")) {
          return `<h2>${escapeHtml(trimmed.slice(3).trim())}</h2>`;
        }
        const safeLines = escapeHtml(trimmed).replace(/\n/g, "<br>");
        return `<p>${safeLines}</p>`;
      })
      .join("");
  }

  function countBanglaWords(text) {
    const matches = (text || "").match(/[\u0980-\u09FF]+|[A-Za-z0-9]+/g);
    return matches ? matches.length : 0;
  }

  const state = {
    view: "studio",
    theme: localStorage.getItem("kothamahal_theme") || "night",
    proseSize: Number(localStorage.getItem("kothamahal_prose_size")) || 19,
    zen: false,
    editMode: false,
    streaming: false,
    waitingFirstToken: false,
    userScrolledUp: false,
    streamQueue: [],
    streamRafId: null,
    streamDonePayload: null,
    streamStopped: false,
    abortController: null,
    selectedBackend: "transformers",
    model: { loaded: false, model_label: "মডেল লোড করুন", backend: null, device: "" },
    categories: [],
    tones: [],
    lengths: [],
    starters: {},
    starterCursor: {},
    selectedCategory: "",
    selectedTone: "",
    selectedLength: "",
    currentStory: "",
    stories: [],
    libraryFilter: "সব",
    librarySearch: "",
    selectedStoryFilename: null,
    selectedStoryData: null,
    datasetStats: null,
  };

  const el = {
    navTabs: document.querySelectorAll(".nav-tab"),
    views: {
      studio: document.getElementById("view-studio"),
      library: document.getElementById("view-library"),
      dataset: document.getElementById("view-dataset"),
    },
    brandBtn: document.getElementById("brandBtn"),
    libraryCountBadge: document.getElementById("libraryCountBadge"),
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    openModelDrawerBtn: document.getElementById("openModelDrawerBtn"),
    modelStatusDot: document.getElementById("modelStatusDot"),
    modelStatusText: document.getElementById("modelStatusText"),

    // Studio Composer
    studioLayout: document.getElementById("studioLayout"),
    categoryChips: document.getElementById("categoryChips"),
    addCustomCatToggle: document.getElementById("addCustomCatToggle"),
    customCatBox: document.getElementById("customCatBox"),
    customCatInput: document.getElementById("customCatInput"),
    addCustomCatBtn: document.getElementById("addCustomCatBtn"),
    toneChips: document.getElementById("toneChips"),
    lengthSegments: document.getElementById("lengthSegments"),
    lengthHint: document.getElementById("lengthHint"),
    inspireBtn: document.getElementById("inspireBtn"),
    premiseInput: document.getElementById("premiseInput"),
    tagsInput: document.getElementById("tagsInput"),
    titleInput: document.getElementById("titleInput"),
    tempSlider: document.getElementById("tempSlider"),
    tempVal: document.getElementById("tempVal"),
    maxTokensSlider: document.getElementById("maxTokensSlider"),
    maxTokensVal: document.getElementById("maxTokensVal"),
    topPSlider: document.getElementById("topPSlider"),
    topPVal: document.getElementById("topPVal"),
    repSlider: document.getElementById("repSlider"),
    repVal: document.getElementById("repVal"),
    seedInput: document.getElementById("seedInput"),
    generateBtn: document.getElementById("generateBtn"),
    generateBtnText: document.getElementById("generateBtnText"),
    stopBtn: document.getElementById("stopBtn"),

    // Manuscript Stage
    zenToggleBtn: document.getElementById("zenToggleBtn"),
    activeGenreBadge: document.getElementById("activeGenreBadge"),
    streamingBadge: document.getElementById("streamingBadge"),
    fontDecBtn: document.getElementById("fontDecBtn"),
    fontIncBtn: document.getElementById("fontIncBtn"),
    editModeBtn: document.getElementById("editModeBtn"),
    copyStoryBtn: document.getElementById("copyStoryBtn"),
    downloadStoryBtn: document.getElementById("downloadStoryBtn"),
    saveStoryBtn: document.getElementById("saveStoryBtn"),
    manuscriptScroll: document.getElementById("manuscriptScroll"),
    emptyState: document.getElementById("emptyState"),
    emptyModelCallout: document.getElementById("emptyModelCallout"),
    emptyLoadModelBtn: document.getElementById("emptyLoadModelBtn"),
    emptyStarters: document.getElementById("emptyStarters"),
    readerCanvas: document.getElementById("readerCanvas"),
    thinkingIndicator: document.getElementById("thinkingIndicator"),
    proseOutput: document.getElementById("proseOutput"),
    storyEditor: document.getElementById("storyEditor"),
    scrollLiveBtn: document.getElementById("scrollLiveBtn"),
    continuationBar: document.getElementById("continuationBar"),
    continuationInput: document.getElementById("continuationInput"),
    continueBtn: document.getElementById("continueBtn"),
    clearStoryBtn: document.getElementById("clearStoryBtn"),
    wordCountStat: document.getElementById("wordCountStat"),
    readTimeStat: document.getElementById("readTimeStat"),

    // Library
    librarySearchInput: document.getElementById("librarySearchInput"),
    libraryFilterChips: document.getElementById("libraryFilterChips"),
    libraryList: document.getElementById("libraryList"),
    libraryReaderEmpty: document.getElementById("libraryReaderEmpty"),
    libraryReaderContent: document.getElementById("libraryReaderContent"),
    libraryReaderMeta: document.getElementById("libraryReaderMeta"),
    libraryProseBody: document.getElementById("libraryProseBody"),
    openInStudioBtn: document.getElementById("openInStudioBtn"),
    libraryDownloadBtn: document.getElementById("libraryDownloadBtn"),
    libraryDeleteBtn: document.getElementById("libraryDeleteBtn"),

    // Dataset
    datasetSourceDesc: document.getElementById("datasetSourceDesc"),
    prepareDatasetBtn: document.getElementById("prepareDatasetBtn"),
    datasetMetrics: document.getElementById("datasetMetrics"),
    categoryBars: document.getElementById("categoryBars"),

    // Drawer
    modelDrawerBackdrop: document.getElementById("modelDrawerBackdrop"),
    modelDrawer: document.getElementById("modelDrawer"),
    closeModelDrawerBtn: document.getElementById("closeModelDrawerBtn"),
    drawerActiveStatus: document.getElementById("drawerActiveStatus"),
    backendTabs: document.querySelectorAll("#backendTabs .seg-btn"),
    panes: {
      transformers: document.getElementById("pane-transformers"),
      gguf: document.getElementById("pane-gguf"),
      ollama: document.getElementById("pane-ollama"),
    },
    baseModelInput: document.getElementById("baseModelInput"),
    adapterSelect: document.getElementById("adapterSelect"),
    promptFormatSelect: document.getElementById("promptFormatSelect"),
    refreshModelsBtn: document.getElementById("refreshModelsBtn"),
    ggufSelect: document.getElementById("ggufSelect"),
    ggufManualInput: document.getElementById("ggufManualInput"),
    refreshGgufBtn: document.getElementById("refreshGgufBtn"),
    gpuLayersInput: document.getElementById("gpuLayersInput"),
    gpuLayersVal: document.getElementById("gpuLayersVal"),
    ollamaModelInput: document.getElementById("ollamaModelInput"),
    ollamaUrlInput: document.getElementById("ollamaUrlInput"),
    drawerFeedback: document.getElementById("drawerFeedback"),
    loadModelConfirmBtn: document.getElementById("loadModelConfirmBtn"),
    unloadModelBtn: document.getElementById("unloadModelBtn"),
    toastRegion: document.getElementById("toastRegion"),
  };

  function showToast(message, isError = false) {
    const node = document.createElement("div");
    node.className = `toast${isError ? " is-error" : ""}`;
    node.textContent = message;
    el.toastRegion.appendChild(node);
    setTimeout(() => node.remove(), 3400);
  }

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("kothamahal_theme", theme);
  }

  function applyProseSize(px) {
    const clamped = Math.max(15, Math.min(25, px));
    state.proseSize = clamped;
    document.documentElement.style.setProperty("--prose-size", `${clamped}px`);
    localStorage.setItem("kothamahal_prose_size", String(clamped));
  }

  function switchView(name) {
    state.view = name;
    el.navTabs.forEach((btn) => {
      const active = btn.dataset.view === name;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    Object.entries(el.views).forEach(([key, node]) => {
      node.classList.toggle("is-active", key === name);
    });
  }

  function updateModelStatusUI() {
    const m = state.model;
    el.modelStatusDot.classList.toggle("is-ready", Boolean(m.loaded));
    if (m.loaded) {
      const shortName = m.model_label.split("/").pop();
      el.modelStatusText.textContent = m.device ? `${shortName} (${m.device})` : shortName;
      el.drawerActiveStatus.textContent = `সংযুক্ত: ${m.model_label}${m.device ? ` · ${m.device}` : ""}`;
      el.unloadModelBtn.classList.remove("is-hidden");
      el.emptyModelCallout.classList.add("is-hidden");
    } else {
      el.modelStatusText.textContent = "মডেল লোড করুন";
      el.drawerActiveStatus.textContent = "কোনো মডেল লোড করা হয়নি";
      el.unloadModelBtn.classList.add("is-hidden");
      el.emptyModelCallout.classList.remove("is-hidden");
    }
  }

  function renderCategories() {
    el.categoryChips.innerHTML = "";
    state.categories.forEach((cat) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `chip${cat === state.selectedCategory ? " is-selected" : ""}`;
      btn.textContent = cat;
      btn.setAttribute("aria-checked", String(cat === state.selectedCategory));
      btn.addEventListener("click", () => {
        state.selectedCategory = cat;
        el.activeGenreBadge.textContent = cat;
        renderCategories();
      });
      el.categoryChips.appendChild(btn);
    });
    el.activeGenreBadge.textContent = state.selectedCategory || "রোমান্টিক গল্প";
  }

  function renderTones() {
    el.toneChips.innerHTML = "";
    state.tones.forEach((tone) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `chip chip-sm${tone === state.selectedTone ? " is-selected" : ""}`;
      btn.textContent = tone;
      btn.addEventListener("click", () => {
        state.selectedTone = state.selectedTone === tone ? "" : tone;
        renderTones();
      });
      el.toneChips.appendChild(btn);
    });
  }

  function renderLengths() {
    el.lengthSegments.innerHTML = "";
    state.lengths.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `seg-btn${item.value === state.selectedLength ? " is-active" : ""}`;
      btn.textContent = item.short_label;
      btn.addEventListener("click", () => {
        state.selectedLength = item.value;
        el.lengthHint.textContent = `~${toBn(item.min_words)}–${toBn(item.max_words)} শব্দ`;
        el.maxTokensSlider.value = String(item.tokens);
        el.maxTokensVal.textContent = String(item.tokens);
        renderLengths();
      });
      el.lengthSegments.appendChild(btn);
    });
    const activeItem = state.lengths.find((l) => l.value === state.selectedLength) || state.lengths[0];
    if (activeItem) {
      el.lengthHint.textContent = `~${toBn(activeItem.min_words)}–${toBn(activeItem.max_words)} শব্দ`;
    }
  }

  function renderEmptyStarters() {
    el.emptyStarters.innerHTML = "";
    const picks = [];
    Object.entries(state.starters).forEach(([cat, list]) => {
      if (list.length > 0 && picks.length < 3) {
        picks.push({ category: cat, ...list[0] });
      }
    });
    picks.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "starter-row";
      btn.innerHTML = `
        <div>
          <div class="starter-title">${escapeHtml(item.title)}</div>
          <div class="starter-premise">${escapeHtml(item.premise)}</div>
        </div>
        <span class="starter-cat">${escapeHtml(item.category)}</span>
      `;
      btn.addEventListener("click", () => {
        state.selectedCategory = item.category;
        if (!state.categories.includes(item.category)) state.categories.unshift(item.category);
        state.selectedTone = item.tone || state.selectedTone;
        el.premiseInput.value = item.premise;
        el.tagsInput.value = item.tags || "";
        el.titleInput.value = item.title || "";
        renderCategories();
        renderTones();
        showToast("গল্পের সূচনা যোগ করা হয়েছে — এখন 'গল্প তৈরি করুন' চাপুন");
      });
      el.emptyStarters.appendChild(btn);
    });
  }

  function syncProseDom(rawText, showCaret) {
    const normalized = (rawText || "").replace(/\r\n/g, "\n");
    const blocks = normalized ? normalized.split(/\n{2,}/) : [];
    const container = el.proseOutput;

    // Remove previous caret before updating text nodes
    const oldCaret = container.querySelector(".stream-caret");
    if (oldCaret) oldCaret.remove();

    if (blocks.length === 0) {
      container.innerHTML = "";
      return;
    }

    // Remove extra trailing nodes if block count shrank
    while (container.children.length > blocks.length) {
      container.lastElementChild.remove();
    }

    blocks.forEach((rawBlock, idx) => {
      let tag = "p";
      let content = rawBlock;
      if (rawBlock.startsWith("# ")) {
        tag = "h1";
        content = rawBlock.slice(2);
      } else if (rawBlock.startsWith("## ")) {
        tag = "h2";
        content = rawBlock.slice(3);
      }

      let node = container.children[idx];
      if (!node || node.tagName.toLowerCase() !== tag) {
        const fresh = document.createElement(tag);
        fresh.className = "prose-block-enter";
        if (node) container.replaceChild(fresh, node);
        else container.appendChild(fresh);
        node = fresh;
      }

      // Only touch DOM when text changed so completed paragraphs stay rock-steady
      if (node.dataset.raw !== content) {
        node.dataset.raw = content;
        node.innerHTML = escapeHtml(content).replace(/\n/g, "<br>");
      }
    });

    if (showCaret && container.lastElementChild) {
      const caret = document.createElement("span");
      caret.className = "stream-caret";
      caret.setAttribute("aria-hidden", "true");
      container.lastElementChild.appendChild(caret);
    }
  }

  function updateStats(text) {
    const words = countBanglaWords(text);
    const minutes = Math.max(words > 0 ? 1 : 0, Math.round(words / 170));
    el.wordCountStat.textContent = `${toBn(words)} শব্দ`;
    el.readTimeStat.textContent = `পাঠকাল ~${toBn(minutes)} মিনিট`;
  }

  function scrollManuscriptToBottom(smooth = false) {
    if (state.userScrolledUp) return;
    el.manuscriptScroll.scrollTo({
      top: el.manuscriptScroll.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  }

  function updateStoryDisplay(text) {
    state.currentStory = text || "";
    const hasStory = state.currentStory.trim().length > 0;
    const showReader = hasStory || state.streaming;

    el.emptyState.classList.toggle("is-hidden", showReader);
    el.readerCanvas.classList.toggle("is-hidden", !showReader);
    el.thinkingIndicator.classList.toggle("is-hidden", !state.waitingFirstToken);
    el.continuationBar.classList.toggle("is-hidden", !hasStory || state.streaming);

    el.editModeBtn.disabled = !hasStory || state.streaming;
    el.copyStoryBtn.disabled = !hasStory;
    el.downloadStoryBtn.disabled = !hasStory;
    el.saveStoryBtn.disabled = !hasStory || state.streaming;

    if (state.editMode) {
      el.storyEditor.value = state.currentStory;
    } else {
      syncProseDom(state.currentStory, state.streaming && !state.waitingFirstToken);
    }

    updateStats(state.currentStory);
  }

  function setStreamingState(active) {
    state.streaming = active;
    if (!active) {
      state.waitingFirstToken = false;
      el.scrollLiveBtn.classList.add("is-hidden");
    }
    el.generateBtn.classList.toggle("is-hidden", active);
    el.stopBtn.classList.toggle("is-hidden", !active);
    el.streamingBadge.classList.toggle("is-hidden", !active);
    el.continueBtn.disabled = active;
    if (active && state.editMode) {
      toggleEditMode(false);
    }
    updateStoryDisplay(state.currentStory);
  }

  function finishTypewriter(continueExisting) {
    if (state.streamRafId) {
      cancelAnimationFrame(state.streamRafId);
      state.streamRafId = null;
    }
    const finalPayload = state.streamDonePayload;
    state.streamQueue = [];
    state.streamDonePayload = null;
    state.abortController = null;
    if (finalPayload && typeof finalPayload.text === "string" && !state.streamStopped) {
      state.currentStory = finalPayload.text;
    }
    if (continueExisting && !state.streamStopped) {
      el.continuationInput.value = "";
    }
    setStreamingState(false);
  }

  function startTypewriterLoop(continueExisting) {
    if (state.streamRafId) return;
    let lastFrame = 0;

    function tick(now) {
      // Smooth ~30fps-60fps adaptive Bangla grapheme drip (ChatGPT feel)
      if (now - lastFrame >= 18) {
        lastFrame = now;
        const backlog = state.streamQueue.length;
        if (backlog > 0) {
          const step =
            backlog > 120 ? Math.ceil(backlog / 8)
            : backlog > 45 ? 4
            : backlog > 18 ? 2
            : 1;
          const batch = state.streamQueue.splice(0, step).join("");
          state.waitingFirstToken = false;
          state.currentStory += batch;
          updateStoryDisplay(state.currentStory);
          scrollManuscriptToBottom(false);
        } else if (state.streamDonePayload !== null) {
          finishTypewriter(continueExisting);
          return;
        }
      }
      if (state.streaming) {
        state.streamRafId = requestAnimationFrame(tick);
      } else {
        state.streamRafId = null;
      }
    }

    state.streamRafId = requestAnimationFrame(tick);
  }

  function toggleEditMode(force) {
    const next = typeof force === "boolean" ? force : !state.editMode;
    state.editMode = next;
    el.editModeBtn.classList.toggle("is-active", next);
    el.editModeBtn.textContent = next ? "পাঠ মোড" : "সম্পাদনা";
    el.proseOutput.classList.toggle("is-hidden", next);
    el.storyEditor.classList.toggle("is-hidden", !next);
    if (next) {
      el.storyEditor.value = state.currentStory;
      el.storyEditor.focus();
    } else {
      state.currentStory = el.storyEditor.value;
      updateStoryDisplay(state.currentStory);
    }
  }

  async function runGeneration({ continueExisting = false } = {}) {
    if (state.streaming) return;
    if (!state.model.loaded) {
      openDrawer();
      setDrawerFeedback("আগে একটি মডেল লোড করুন, তারপর গল্প তৈরি করা যাবে।", "error");
      return;
    }

    if (state.editMode) {
      toggleEditMode(false);
    }

    const existing = continueExisting ? state.currentStory.trim() : "";
    const direction = continueExisting ? el.continuationInput.value.trim() : "";

    state.streamQueue = [];
    state.streamDonePayload = null;
    state.streamStopped = false;
    state.userScrolledUp = false;
    state.waitingFirstToken = true;

    if (!continueExisting) {
      state.currentStory = "";
    } else if (existing) {
      state.currentStory = `${existing}\n\n`;
    }

    const payload = {
      category: state.selectedCategory || "রোমান্টিক গল্প",
      tone: state.selectedTone || "",
      length: state.selectedLength || "ছোট (Short)",
      tags: el.tagsInput.value.trim(),
      premise: el.premiseInput.value.trim(),
      title: el.titleInput.value.trim(),
      max_new_tokens: Number(el.maxTokensSlider.value),
      temperature: Number(el.tempSlider.value),
      top_p: Number(el.topPSlider.value),
      repetition_penalty: Number(el.repSlider.value),
      seed: Number(el.seedInput.value),
      existing_story: existing,
      continuation_direction: direction,
    };

    const controller = new AbortController();
    state.abortController = controller;
    setStreamingState(true);
    startTypewriterLoop(continueExisting);

    try {
      const response = await fetch("/api/generate/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error(`সার্ভার ত্রুটি (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let currentEvent = "message";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let newlineIdx;
        while ((newlineIdx = buffer.indexOf("\n")) !== -1) {
          const line = buffer.slice(0, newlineIdx).replace(/\r$/, "");
          buffer = buffer.slice(newlineIdx + 1);

          if (!line) {
            currentEvent = "message";
            continue;
          }
          if (line.startsWith(":")) continue;
          if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
            continue;
          }
          if (line.startsWith("data:")) {
            const raw = line.slice(5).trim();
            if (!raw) continue;
            const parsed = JSON.parse(raw);
            if (currentEvent === "delta" && parsed.delta) {
              state.streamQueue.push(...splitGraphemes(parsed.delta));
            } else if (currentEvent === "token" && parsed.text) {
              // Backwards compatibility fallback
              state.waitingFirstToken = false;
              updateStoryDisplay(parsed.text);
              scrollManuscriptToBottom(false);
            } else if (currentEvent === "done") {
              state.streamDonePayload = parsed;
            } else if (currentEvent === "error") {
              showToast(parsed.message || "গল্প তৈরিতে সমস্যা হয়েছে", true);
              state.streamDonePayload = { text: state.currentStory, stopped: true };
            }
          }
        }
      }

      if (state.streamDonePayload === null) {
        state.streamDonePayload = { text: state.currentStory, stopped: false };
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        showToast(err.message || "স্ট্রিমিং সংযোগ বিচ্ছিন্ন হয়েছে", true);
      }
      state.streamStopped = true;
      finishTypewriter(continueExisting);
    }
  }

  async function stopGeneration() {
    state.streamStopped = true;
    try {
      await fetch("/api/generate/stop", { method: "POST" });
    } catch (_) {}
    if (state.abortController) {
      state.abortController.abort();
    }
    finishTypewriter(false);
    showToast("গল্প তৈরি থামানো হয়েছে");
  }

  /* ==================== LIBRARY ==================== */
  function renderLibrary() {
    el.libraryCountBadge.textContent = toBn(state.stories.length);

    const cats = ["সব", ...new Set(state.stories.map((s) => s.category))];
    el.libraryFilterChips.innerHTML = "";
    cats.forEach((cat) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `chip chip-sm${state.libraryFilter === cat ? " is-selected" : ""}`;
      btn.textContent = cat;
      btn.addEventListener("click", () => {
        state.libraryFilter = cat;
        renderLibrary();
      });
      el.libraryFilterChips.appendChild(btn);
    });

    const query = state.librarySearch.trim().toLowerCase();
    const filtered = state.stories.filter((s) => {
      const matchesCat = state.libraryFilter === "সব" || s.category === state.libraryFilter;
      const matchesSearch =
        !query ||
        s.title.toLowerCase().includes(query) ||
        s.category.toLowerCase().includes(query) ||
        s.excerpt.toLowerCase().includes(query);
      return matchesCat && matchesSearch;
    });

    el.libraryList.innerHTML = "";
    if (filtered.length === 0) {
      el.libraryList.innerHTML = `<div style="padding:20px;text-align:center;color:var(--text-muted);font-size:0.9rem;">এখনো কোনো সংরক্ষিত গল্প নেই।</div>`;
      return;
    }

    filtered.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `library-item${state.selectedStoryFilename === item.filename ? " is-selected" : ""}`;
      btn.innerHTML = `
        <div class="library-item-title">${escapeHtml(item.title)}</div>
        <div class="library-item-meta">
          <span>${escapeHtml(item.category)}</span>
          <span>${toBn(item.word_count)} শব্দ</span>
        </div>
        <div class="library-item-excerpt">${escapeHtml(item.excerpt)}</div>
      `;
      btn.addEventListener("click", () => openLibraryStory(item.filename));
      el.libraryList.appendChild(btn);
    });
  }

  async function openLibraryStory(filename) {
    try {
      const res = await fetch(`/api/stories/${encodeURIComponent(filename)}`);
      if (!res.ok) throw new Error("গল্পটি পড়া যায়নি");
      const data = await res.json();
      state.selectedStoryFilename = filename;
      state.selectedStoryData = data;
      renderLibrary();

      el.libraryReaderEmpty.classList.add("is-hidden");
      el.libraryReaderContent.classList.remove("is-hidden");
      el.libraryReaderMeta.innerHTML = `
        <span class="active-genre-tag">${escapeHtml(data.category)}</span>
        <span class="field-hint">${toBn(data.word_count)} শব্দ · ${escapeHtml(data.saved_at)}</span>
      `;
      const hasHeading = data.body.trim().startsWith("#");
      const fullText = hasHeading ? data.body : `# ${data.title}\n\n${data.body}`;
      el.libraryProseBody.innerHTML = renderStoryHtml(fullText);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  /* ==================== DATASET VIEW ==================== */
  function renderDataset() {
    const stats = state.datasetStats;
    if (!stats) {
      el.datasetMetrics.innerHTML = `
        <div class="metric-cell"><div class="metric-label">প্রস্তুত গল্প</div><div class="metric-value">০</div></div>
      `;
      el.categoryBars.innerHTML = `<p class="panel-note">এখনো ডেটাসেট প্রস্তুত করা হয়নি। উপরের <strong>ডেটাসেট প্রস্তুত করুন</strong> বাটনে ক্লিক করুন।</p>`;
      return;
    }

    const wc = stats.word_count_stats || {};
    const purity = Math.round((stats.avg_bangla_script_ratio || 0) * 100);
    el.datasetSourceDesc.innerHTML = `সর্বশেষ উৎস: <code>${escapeHtml(stats.source_path || "data/sample")}</code> — নতুন গল্প যোগ করতে <code>data/raw/</code> ফোল্ডারে রাখুন।`;

    el.datasetMetrics.innerHTML = `
      <div class="metric-cell">
        <div class="metric-label">মোট পরিষ্কার গল্প</div>
        <div class="metric-value">${toBn(stats.total_cleaned || 0)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">ট্রেইন / ভ্যালিডেশন</div>
        <div class="metric-value">${toBn(stats.train_count || 0)} / ${toBn(stats.val_count || 0)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">বাংলা ইউনিকোড মান</div>
        <div class="metric-value">${toBn(purity)}%</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">গড় শব্দ সংখ্যা</div>
        <div class="metric-value">${toBn(Math.round(wc.mean || 0))}</div>
      </div>
    `;

    const entries = Object.entries(stats.categories || {}).sort((a, b) => b[1] - a[1]);
    const maxVal = Math.max(1, ...entries.map(([, c]) => c));
    el.categoryBars.innerHTML = entries
      .map(([cat, count]) => {
        const pct = Math.max(6, Math.round((count / maxVal) * 100));
        return `
          <div class="bar-item">
            <div class="bar-head">
              <span>${escapeHtml(cat)}</span>
              <span class="bar-count">${toBn(count)}টি গল্প</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          </div>
        `;
      })
      .join("");
  }

  /* ==================== MODEL DRAWER ==================== */
  function openDrawer() {
    el.modelDrawerBackdrop.classList.remove("is-hidden");
    el.modelDrawer.classList.remove("is-hidden");
    el.drawerFeedback.classList.add("is-hidden");
  }

  function closeDrawer() {
    el.modelDrawerBackdrop.classList.add("is-hidden");
    el.modelDrawer.classList.add("is-hidden");
  }

  function setDrawerFeedback(message, kind = "") {
    el.drawerFeedback.textContent = message;
    el.drawerFeedback.className = "drawer-feedback";
    if (kind === "error") el.drawerFeedback.classList.add("is-error");
    if (kind === "success") el.drawerFeedback.classList.add("is-success");
  }

  function populateDiscoveredModels(adapters = [], ggufs = []) {
    const prevAdapter = el.adapterSelect.value;
    el.adapterSelect.innerHTML = `<option value="">কোনো LoRA নয় — শুধু Base Model</option>`;
    adapters.forEach((path) => {
      const opt = document.createElement("option");
      opt.value = path;
      opt.textContent = path.split(/[\\/]/).slice(-2).join("/");
      el.adapterSelect.appendChild(opt);
    });
    if (adapters.includes(prevAdapter)) el.adapterSelect.value = prevAdapter;
    else if (adapters.length > 0 && !prevAdapter) el.adapterSelect.value = adapters[0];

    el.ggufSelect.innerHTML = ggufs.length
      ? ggufs
          .map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p.split(/[\\/]/).pop())}</option>`)
          .join("")
      : `<option value="">models/ ফোল্ডারে কোনো .gguf ফাইল নেই</option>`;
  }

  async function loadSelectedModel() {
    const backend = state.selectedBackend;
    const payload = {
      backend,
      base_model: el.baseModelInput.value.trim(),
      adapter_path: el.adapterSelect.value,
      prompt_format: el.promptFormatSelect.value,
      gguf_path: el.ggufManualInput.value.trim() || el.ggufSelect.value,
      gpu_layers: Number(el.gpuLayersInput.value),
      ollama_model: el.ollamaModelInput.value.trim(),
      ollama_url: el.ollamaUrlInput.value.trim(),
    };

    el.loadModelConfirmBtn.disabled = true;
    el.loadModelConfirmBtn.textContent = "লোড হচ্ছে...";
    setDrawerFeedback("মডেল লোড হচ্ছে — প্রথমবার ডাউনলোড হলে একটু সময় লাগতে পারে...");

    try {
      const res = await fetch("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "মডেল লোড ব্যর্থ হয়েছে");

      state.model = data.model;
      updateModelStatusUI();
      setDrawerFeedback(data.message, "success");
      showToast("মডেল সফলভাবে লোড হয়েছে");
      setTimeout(closeDrawer, 650);
    } catch (err) {
      setDrawerFeedback(err.message, "error");
    } finally {
      el.loadModelConfirmBtn.disabled = false;
      el.loadModelConfirmBtn.textContent = "মডেল লোড করুন";
    }
  }

  function downloadMarkdown(filename, content) {
    const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  /* ==================== BOOTSTRAP & EVENTS ==================== */
  async function bootstrap() {
    applyTheme(state.theme);
    applyProseSize(state.proseSize);

    try {
      const res = await fetch("/api/bootstrap");
      const data = await res.json();
      state.model = data.model || state.model;
      state.categories = data.categories || [];
      state.tones = data.tones || [];
      state.lengths = data.lengths || [];
      state.starters = data.starters || {};
      state.stories = data.stories || [];
      state.datasetStats = data.dataset_stats || null;

      state.selectedCategory = state.categories[0] || "রোমান্টিক গল্প";
      state.selectedTone = state.tones[0] || "";
      state.selectedLength = state.lengths[0]?.value || "ছোট (Short)";
      if (state.lengths[0]) {
        el.maxTokensSlider.value = String(state.lengths[0].tokens);
        el.maxTokensVal.textContent = String(state.lengths[0].tokens);
      }

      updateModelStatusUI();
      renderCategories();
      renderTones();
      renderLengths();
      renderEmptyStarters();
      populateDiscoveredModels(data.adapters || [], data.gguf_models || []);
      renderLibrary();
      renderDataset();
    } catch (err) {
      showToast("সার্ভারের সাথে সংযোগ স্থাপন করা যায়নি", true);
    }
  }

  // Navigation & Theme
  el.navTabs.forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
  el.brandBtn.addEventListener("click", () => switchView("studio"));
  el.themeToggleBtn.addEventListener("click", () => {
    applyTheme(state.theme === "night" ? "paper" : "night");
  });

  // Custom Category Inline Add
  el.addCustomCatToggle.addEventListener("click", () => {
    el.customCatBox.classList.toggle("is-hidden");
    if (!el.customCatBox.classList.contains("is-hidden")) el.customCatInput.focus();
  });
  function addCustomCategory() {
    const val = el.customCatInput.value.trim();
    if (!val) return;
    if (!state.categories.includes(val)) state.categories.unshift(val);
    state.selectedCategory = val;
    el.customCatInput.value = "";
    el.customCatBox.classList.add("is-hidden");
    renderCategories();
  }
  el.addCustomCatBtn.addEventListener("click", addCustomCategory);
  el.customCatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      addCustomCategory();
    }
  });

  // Inspire Me
  el.inspireBtn.addEventListener("click", () => {
    const cat = state.selectedCategory;
    const pool = state.starters[cat] || Object.values(state.starters).flat();
    if (!pool.length) return;
    const idx = state.starterCursor[cat] || 0;
    const item = pool[idx % pool.length];
    state.starterCursor[cat] = idx + 1;
    el.premiseInput.value = item.premise || "";
    el.tagsInput.value = item.tags || "";
    el.titleInput.value = item.title || "";
    if (item.tone) {
      state.selectedTone = item.tone;
      renderTones();
    }
    showToast("নতুন বাংলা গল্পের আইডিয়া যোগ হয়েছে");
  });

  // Sliders
  el.tempSlider.addEventListener("input", () => (el.tempVal.textContent = Number(el.tempSlider.value).toFixed(2)));
  el.maxTokensSlider.addEventListener("input", () => (el.maxTokensVal.textContent = el.maxTokensSlider.value));
  el.topPSlider.addEventListener("input", () => (el.topPVal.textContent = Number(el.topPSlider.value).toFixed(2)));
  el.repSlider.addEventListener("input", () => (el.repVal.textContent = Number(el.repSlider.value).toFixed(2)));
  el.gpuLayersInput.addEventListener("input", () => (el.gpuLayersVal.textContent = el.gpuLayersInput.value));

  // Studio Actions
  el.generateBtn.addEventListener("click", () => runGeneration({ continueExisting: false }));
  el.continueBtn.addEventListener("click", () => runGeneration({ continueExisting: true }));
  el.stopBtn.addEventListener("click", stopGeneration);
  el.clearStoryBtn.addEventListener("click", () => {
    if (state.editMode) toggleEditMode(false);
    updateStoryDisplay("");
  });
  el.zenToggleBtn.addEventListener("click", () => {
    state.zen = !state.zen;
    el.studioLayout.classList.toggle("is-zen", state.zen);
  });
  el.fontDecBtn.addEventListener("click", () => applyProseSize(state.proseSize - 1));
  el.fontIncBtn.addEventListener("click", () => applyProseSize(state.proseSize + 1));
  el.editModeBtn.addEventListener("click", () => toggleEditMode());

  // Smart ChatGPT-style auto-scroll detection
  el.manuscriptScroll.addEventListener("scroll", () => {
    const distFromBottom =
      el.manuscriptScroll.scrollHeight - el.manuscriptScroll.scrollTop - el.manuscriptScroll.clientHeight;
    state.userScrolledUp = distFromBottom > 72;
    el.scrollLiveBtn.classList.toggle("is-hidden", !(state.streaming && state.userScrolledUp));
  });

  el.scrollLiveBtn.addEventListener("click", () => {
    state.userScrolledUp = false;
    el.scrollLiveBtn.classList.add("is-hidden");
    scrollManuscriptToBottom(true);
  });
  el.storyEditor.addEventListener("input", () => {
    state.currentStory = el.storyEditor.value;
    const words = countBanglaWords(state.currentStory);
    const minutes = Math.max(words > 0 ? 1 : 0, Math.round(words / 170));
    el.wordCountStat.textContent = `${toBn(words)} শব্দ`;
    el.readTimeStat.textContent = `পাঠকাল ~${toBn(minutes)} মিনিট`;
  });

  el.copyStoryBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(state.currentStory);
      showToast("গল্পটি কপি করা হয়েছে");
    } catch (_) {
      showToast("কপি করা যায়নি", true);
    }
  });

  el.downloadStoryBtn.addEventListener("click", () => {
    const name = `${(el.titleInput.value.trim() || state.selectedCategory || "story").replace(/\s+/g, "_")}.md`;
    downloadMarkdown(name, state.currentStory);
    showToast("ফাইল ডাউনলোড শুরু হয়েছে");
  });

  el.saveStoryBtn.addEventListener("click", async () => {
    if (state.editMode) toggleEditMode(false);
    try {
      const res = await fetch("/api/stories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category: state.selectedCategory,
          tone: state.selectedTone,
          length: state.selectedLength,
          tags: el.tagsInput.value.trim(),
          premise: el.premiseInput.value.trim(),
          title: el.titleInput.value.trim(),
          story: state.currentStory,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "সংরক্ষণ ব্যর্থ হয়েছে");
      state.stories = data.stories || [];
      renderLibrary();
      showToast("পাঠাগারে সংরক্ষিত হয়েছে");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Library Actions
  el.librarySearchInput.addEventListener("input", () => {
    state.librarySearch = el.librarySearchInput.value;
    renderLibrary();
  });

  el.openInStudioBtn.addEventListener("click", () => {
    if (!state.selectedStoryData) return;
    const d = state.selectedStoryData;
    state.selectedCategory = d.category || state.selectedCategory;
    if (!state.categories.includes(state.selectedCategory)) state.categories.unshift(state.selectedCategory);
    el.titleInput.value = d.title || "";
    el.tagsInput.value = d.tags || "";
    el.premiseInput.value = d.premise || "";
    renderCategories();
    updateStoryDisplay(d.body || "");
    switchView("studio");
    showToast("গল্পটি স্টুডিওতে খোলা হয়েছে — চাইলে এখান থেকেই চালিয়ে যান");
  });

  el.libraryDownloadBtn.addEventListener("click", () => {
    if (!state.selectedStoryData) return;
    downloadMarkdown(state.selectedStoryData.filename, state.selectedStoryData.body);
  });

  el.libraryDeleteBtn.addEventListener("click", async () => {
    if (!state.selectedStoryFilename) return;
    try {
      const res = await fetch(`/api/stories/${encodeURIComponent(state.selectedStoryFilename)}`, {
        method: "DELETE",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "মুছে ফেলা যায়নি");
      state.stories = data.stories || [];
      state.selectedStoryFilename = null;
      state.selectedStoryData = null;
      el.libraryReaderEmpty.classList.remove("is-hidden");
      el.libraryReaderContent.classList.add("is-hidden");
      renderLibrary();
      showToast("গল্পটি মুছে ফেলা হয়েছে");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Dataset Prepare Action
  el.prepareDatasetBtn.addEventListener("click", async () => {
    el.prepareDatasetBtn.disabled = true;
    el.prepareDatasetBtn.textContent = "প্রস্তুত হচ্ছে...";
    try {
      const res = await fetch("/api/dataset/prepare", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "ডেটাসেট প্রস্তুতি ব্যর্থ হয়েছে");
      state.datasetStats = data.dataset_stats;
      state.categories = data.categories || state.categories;
      state.tones = data.tones || state.tones;
      renderCategories();
      renderTones();
      renderDataset();
      showToast("বাংলা ডেটাসেট সফলভাবে প্রস্তুত হয়েছে");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      el.prepareDatasetBtn.disabled = false;
      el.prepareDatasetBtn.textContent = "ডেটাসেট প্রস্তুত করুন";
    }
  });

  document.querySelectorAll(".copy-cmd-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(btn.dataset.cmd || "");
        showToast("কমান্ড কপি করা হয়েছে");
      } catch (_) {}
    });
  });

  // Drawer Events
  el.openModelDrawerBtn.addEventListener("click", openDrawer);
  el.emptyLoadModelBtn.addEventListener("click", openDrawer);
  el.closeModelDrawerBtn.addEventListener("click", closeDrawer);
  el.modelDrawerBackdrop.addEventListener("click", closeDrawer);

  el.backendTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedBackend = btn.dataset.backend;
      el.backendTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
      Object.entries(el.panes).forEach(([key, pane]) => {
        pane.classList.toggle("is-hidden", key !== state.selectedBackend);
      });
    });
  });

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.baseModelInput.value = btn.dataset.model || "";
    });
  });

  async function refreshDiscovered() {
    try {
      const res = await fetch("/api/models/discover");
      const data = await res.json();
      populateDiscoveredModels(data.adapters || [], data.gguf_models || []);
      showToast("মডেল তালিকা রিফ্রেশ হয়েছে");
    } catch (_) {}
  }
  el.refreshModelsBtn.addEventListener("click", refreshDiscovered);
  el.refreshGgufBtn.addEventListener("click", refreshDiscovered);

  el.loadModelConfirmBtn.addEventListener("click", loadSelectedModel);
  el.unloadModelBtn.addEventListener("click", async () => {
    const res = await fetch("/api/model/unload", { method: "POST" });
    const data = await res.json();
    state.model = data.model;
    updateModelStatusUI();
    showToast("মডেল আনলোড হয়েছে");
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el.modelDrawer.classList.contains("is-hidden")) {
      closeDrawer();
    }
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && state.view === "studio") {
      e.preventDefault();
      if (!state.streaming) runGeneration({ continueExisting: false });
    }
  });

  bootstrap();
})();
