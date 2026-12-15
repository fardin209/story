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

  function formatInlineMarkdown(text) {
    return escapeHtml(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\n/g, "<br>");
  }

  function renderStoryHtml(rawText) {
    const clean = (rawText || "").trim();
    if (!clean) return "";
    const blocks = clean.split(/\n{2,}/);
    return blocks
      .map((block) => {
        const trimmed = block.trim();
        if (!trimmed) return "";
        if (trimmed.startsWith("### ")) {
          return `<h2>${formatInlineMarkdown(trimmed.slice(4).trim())}</h2>`;
        }
        if (trimmed.startsWith("## ")) {
          return `<h2>${formatInlineMarkdown(trimmed.slice(3).trim())}</h2>`;
        }
        if (trimmed.startsWith("# ")) {
          return `<h1>${formatInlineMarkdown(trimmed.slice(2).trim())}</h1>`;
        }
        return `<p>${formatInlineMarkdown(trimmed)}</p>`;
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
    ttsVoices: [],
    audioObjectUrl: null,
    chapterCount: 1,
    selectedCategory: "",
    selectedTone: "",
    selectedLength: "",
    outputScript: "bangla",
    currentStory: "",
    stories: [],
    libraryFilter: "সব",
    librarySearch: "",
    selectedStoryFilename: null,
    selectedStoryData: null,
    datasetStats: null,
    trainStatus: null,
    trainedAdapters: [],
    trainSpeedMode: "turbo",
    trainPollTimer: null,
    trainBannerDismissed: false,
    ingestPollTimer: null,
    ingestLastResultKey: "",
  };

  const el = {
    navTabs: document.querySelectorAll(".nav-tab"),
    views: {
      studio: document.getElementById("view-studio"),
      library: document.getElementById("view-library"),
      dataset: document.getElementById("view-dataset"),
      train: document.getElementById("view-train"),
    },
    trainNavDot: document.getElementById("trainNavDot"),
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
    outputScriptTabs: document.querySelectorAll("#outputScriptTabs .seg-btn"),
    inspireBtn: document.getElementById("inspireBtn"),
    premiseInput: document.getElementById("premiseInput"),
    tagsInput: document.getElementById("tagsInput"),
    titleInput: document.getElementById("titleInput"),
    charactersInput: document.getElementById("charactersInput"),
    settingInput: document.getElementById("settingInput"),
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
    listenBtn: document.getElementById("listenBtn"),
    editModeBtn: document.getElementById("editModeBtn"),
    copyStoryBtn: document.getElementById("copyStoryBtn"),
    exportPdfBtn: document.getElementById("exportPdfBtn"),
    downloadStoryBtn: document.getElementById("downloadStoryBtn"),
    saveStoryBtn: document.getElementById("saveStoryBtn"),
    audioBar: document.getElementById("audioBar"),
    ttsVoiceSelect: document.getElementById("ttsVoiceSelect"),
    ttsRateSelect: document.getElementById("ttsRateSelect"),
    synthesizeAudioBtn: document.getElementById("synthesizeAudioBtn"),
    downloadAudioLink: document.getElementById("downloadAudioLink"),
    closeAudioBarBtn: document.getElementById("closeAudioBarBtn"),
    storyAudioPlayer: document.getElementById("storyAudioPlayer"),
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
    nextChapterBtn: document.getElementById("nextChapterBtn"),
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
    libraryPdfBtn: document.getElementById("libraryPdfBtn"),
    libraryDownloadBtn: document.getElementById("libraryDownloadBtn"),
    libraryDeleteBtn: document.getElementById("libraryDeleteBtn"),

    // Dataset
    datasetSourceDesc: document.getElementById("datasetSourceDesc"),
    prepareDatasetBtn: document.getElementById("prepareDatasetBtn"),
    datasetMetrics: document.getElementById("datasetMetrics"),
    categoryBars: document.getElementById("categoryBars"),
    dsCatInput: document.getElementById("dsCatInput"),
    dsCategoryDatalist: document.getElementById("dsCategoryDatalist"),
    dsTitleInput: document.getElementById("dsTitleInput"),
    dsToneInput: document.getElementById("dsToneInput"),
    dsTagsInput: document.getElementById("dsTagsInput"),
    dsPremiseInput: document.getElementById("dsPremiseInput"),
    dsStoryInput: document.getElementById("dsStoryInput"),
    dsEditorWordCount: document.getElementById("dsEditorWordCount"),
    dsAutoPrepareChk: document.getElementById("dsAutoPrepareChk"),
    addDatasetStoryBtn: document.getElementById("addDatasetStoryBtn"),

    // Train Studio — Story Ingest Hub (Text / YouTube / Audio)
    ingestSourceTabs: document.querySelectorAll("#ingestSourceTabs .seg-btn"),
    ingestPaneYoutube: document.getElementById("ingestPaneYoutube"),
    ingestPaneAudio: document.getElementById("ingestPaneAudio"),
    ytUrlInput: document.getElementById("ytUrlInput"),
    ytModeSelect: document.getElementById("ytModeSelect"),
    ytWhisperModelSelect: document.getElementById("ytWhisperModelSelect"),
    extractYoutubeBtn: document.getElementById("extractYoutubeBtn"),
    audioFileInput: document.getElementById("audioFileInput"),
    audioWhisperModelSelect: document.getElementById("audioWhisperModelSelect"),
    extractAudioBtn: document.getElementById("extractAudioBtn"),
    ingestProgressBox: document.getElementById("ingestProgressBox"),
    ingestProgressFill: document.getElementById("ingestProgressFill"),
    ingestProgressPct: document.getElementById("ingestProgressPct"),
    ingestProgressMsg: document.getElementById("ingestProgressMsg"),
    trainStoryCat: document.getElementById("trainStoryCat"),
    trainStoryTitle: document.getElementById("trainStoryTitle"),
    trainStoryTone: document.getElementById("trainStoryTone"),
    trainStoryTextBox: document.getElementById("trainStoryTextBox"),
    trainStoryWordCount: document.getElementById("trainStoryWordCount"),
    trainSplitLongChk: document.getElementById("trainSplitLongChk"),
    saveTrainTextBtn: document.getElementById("saveTrainTextBtn"),
    saveAndTrainBtn: document.getElementById("saveAndTrainBtn"),

    // Train Studio
    trainSpeedTabs: document.querySelectorAll("#trainSpeedTabs .seg-btn"),
    trainAdapterName: document.getElementById("trainAdapterName"),
    trainBaseModel: document.getElementById("trainBaseModel"),
    trainPromptFormat: document.getElementById("trainPromptFormat"),
    trainCategoryFilter: document.getElementById("trainCategoryFilter"),
    trainEpochs: document.getElementById("trainEpochs"),
    trainSeqLen: document.getElementById("trainSeqLen"),
    trainLoraR: document.getElementById("trainLoraR"),
    trainLr: document.getElementById("trainLr"),
    trainGradAccum: document.getElementById("trainGradAccum"),
    trainSeed: document.getElementById("trainSeed"),
    trainAutoPrepareChk: document.getElementById("trainAutoPrepareChk"),
    trainSmokeTestChk: document.getElementById("trainSmokeTestChk"),
    startTrainBtn: document.getElementById("startTrainBtn"),
    addToQueueBtn: document.getElementById("addToQueueBtn"),
    stopTrainBtn: document.getElementById("stopTrainBtn"),
    queueCountSpan: document.getElementById("queueCountSpan"),
    queueAllCategoriesBtn: document.getElementById("queueAllCategoriesBtn"),
    clearQueueBtn: document.getElementById("clearQueueBtn"),
    trainQueueList: document.getElementById("trainQueueList"),
    runQueueBtn: document.getElementById("runQueueBtn"),
    trainMonitorCard: document.getElementById("trainMonitorCard"),
    trainPhaseSteps: document.querySelectorAll("#trainPhaseSteps .phase-pill"),
    trainStatusBadge: document.getElementById("trainStatusBadge"),
    trainStatusMessage: document.getElementById("trainStatusMessage"),
    trainProgressFill: document.getElementById("trainProgressFill"),
    trainProgressPct: document.getElementById("trainProgressPct"),
    trainEtaLine: document.getElementById("trainEtaLine"),
    trainEtaCardVal: document.getElementById("trainEtaCardVal"),
    globalTrainBanner: document.getElementById("globalTrainBanner"),
    globalTrainDot: document.getElementById("globalTrainDot"),
    globalTrainTitle: document.getElementById("globalTrainTitle"),
    globalTrainMsg: document.getElementById("globalTrainMsg"),
    globalTrainFill: document.getElementById("globalTrainFill"),
    globalTrainPct: document.getElementById("globalTrainPct"),
    globalTrainEta: document.getElementById("globalTrainEta"),
    globalTrainViewBtn: document.getElementById("globalTrainViewBtn"),
    globalTrainStopBtn: document.getElementById("globalTrainStopBtn"),
    globalTrainDismissBtn: document.getElementById("globalTrainDismissBtn"),
    trainStepVal: document.getElementById("trainStepVal"),
    trainLossVal: document.getElementById("trainLossVal"),
    trainEvalLossVal: document.getElementById("trainEvalLossVal"),
    trainElapsedVal: document.getElementById("trainElapsedVal"),
    trainReadyCallout: document.getElementById("trainReadyCallout"),
    loadFinishedAdapterBtn: document.getElementById("loadFinishedAdapterBtn"),
    trainLogConsole: document.getElementById("trainLogConsole"),
    trainedAdaptersList: document.getElementById("trainedAdaptersList"),
    refreshAdaptersBtn: document.getElementById("refreshAdaptersBtn"),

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
    const hw = m.hardware || {};
    el.modelStatusDot.classList.toggle("is-ready", Boolean(m.loaded));
    if (m.loaded) {
      const shortName = m.model_label.split("/").pop();
      el.modelStatusText.textContent = m.device ? `${shortName} (${m.device})` : shortName;
      el.drawerActiveStatus.textContent = `সংযুক্ত: ${m.model_label}${m.device ? ` · ${m.device}` : ""}`;
      el.unloadModelBtn.classList.remove("is-hidden");
      el.emptyModelCallout.classList.add("is-hidden");
    } else {
      el.modelStatusText.textContent = hw.cuda ? `মডেল লোড করুন (${hw.device.replace("NVIDIA GeForce ", "")})` : "মডেল লোড করুন";
      el.drawerActiveStatus.textContent = hw.cuda
        ? `GPU প্রস্তুত: ${hw.device} (${hw.vram_gb} GB VRAM) — এখনো মডেল লোড হয়নি`
        : "কোনো মডেল লোড করা হয়নি (CPU মোড)";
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
      if (rawBlock.startsWith("### ")) {
        tag = "h2";
        content = rawBlock.slice(4);
      } else if (rawBlock.startsWith("## ")) {
        tag = "h2";
        content = rawBlock.slice(3);
      } else if (rawBlock.startsWith("# ")) {
        tag = "h1";
        content = rawBlock.slice(2);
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
        node.innerHTML = formatInlineMarkdown(content);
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

  function detectNextChapterNumber(storyText) {
    const matches = (storyText || "").match(/^##\s*অধ্যায়/gm);
    return (matches ? matches.length : 0) + 2;
  }

  function updateStoryDisplay(text) {
    state.currentStory = text || "";
    const hasStory = state.currentStory.trim().length > 0;
    const showReader = hasStory || state.streaming;

    el.emptyState.classList.toggle("is-hidden", showReader);
    el.readerCanvas.classList.toggle("is-hidden", !showReader);
    el.thinkingIndicator.classList.toggle("is-hidden", !state.waitingFirstToken);
    el.continuationBar.classList.toggle("is-hidden", !hasStory || state.streaming);

    el.listenBtn.disabled = !hasStory || state.streaming;
    el.editModeBtn.disabled = !hasStory || state.streaming;
    el.copyStoryBtn.disabled = !hasStory;
    el.exportPdfBtn.disabled = !hasStory || state.streaming;
    el.downloadStoryBtn.disabled = !hasStory;
    el.saveStoryBtn.disabled = !hasStory || state.streaming;

    const nextChap = detectNextChapterNumber(state.currentStory);
    state.chapterCount = nextChap - 1;
    el.nextChapterBtn.textContent = `+ অধ্যায় ${toBn(nextChap)}`;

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
      // Snappy ChatGPT-speed Bangla grapheme streaming
      if (now - lastFrame >= 10) {
        lastFrame = now;
        const backlog = state.streamQueue.length;
        if (backlog > 0) {
          const step =
            backlog > 40 ? Math.ceil(backlog / 5)
            : backlog > 14 ? 3
            : backlog > 4 ? 2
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

  async function runGeneration({ continueExisting = false, nextChapter = false } = {}) {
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
    const chapterNum = continueExisting && nextChapter ? detectNextChapterNumber(existing) : 0;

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
      characters: el.charactersInput.value.trim(),
      setting: el.settingInput.value.trim(),
      output_script: state.outputScript || "bangla",
      max_new_tokens: Number(el.maxTokensSlider.value),
      temperature: Number(el.tempSlider.value),
      top_p: Number(el.topPSlider.value),
      repetition_penalty: Number(el.repSlider.value),
      seed: Number(el.seedInput.value),
      existing_story: existing,
      continuation_direction: direction,
      chapter_number: chapterNum,
    };

    const controller = new AbortController();
    state.abortController = controller;
    setStreamingState(true);
    startTypewriterLoop(continueExisting);

    // On stacked/narrow viewports, smoothly bring the live writing canvas into view
    if (window.innerWidth <= 760) {
      el.readerCanvas.scrollIntoView({ behavior: "smooth", block: "start" });
    }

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
        state.streamDonePayload = { text: null, stopped: false };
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

      if (Array.isArray(ggufs)) {
        el.ggufSelect.innerHTML = ggufs.length
          ? ggufs
              .map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p.split(/[\\/]/).pop())}</option>`)
              .join("")
          : `<option value="">models/ ফোল্ডারে কোনো .gguf ফাইল নেই</option>`;
      }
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

  function openBanglaBookPdf({ title, category, tone, characters, setting, body }) {
    const cleanTitle = title || category || "বাংলা গল্প";
    const metaParts = [category, tone, characters, setting].filter(Boolean);
    const rendered = renderStoryHtml(body);
    const printWin = window.open("", "_blank", "width=840,height=920");
    if (!printWin) {
      showToast("ব্রাউজারের পপআপ অনুমতি দিন PDF প্রিন্ট করার জন্য", true);
      return;
    }
    printWin.document.write(`<!DOCTYPE html>
<html lang="bn">
<head>
  <meta charset="UTF-8" />
  <title>${escapeHtml(cleanTitle)} — কথামহল</title>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Serif+Bengali:wght@400;600;700&display=swap" rel="stylesheet" />
  <style>
    @page { size: A4; margin: 24mm 22mm; }
    body {
      font-family: "Noto Serif Bengali", "Kalpurush", Georgia, serif;
      color: #18202c;
      background: #ffffff;
      max-width: 64ch;
      margin: 0 auto;
      padding: 24px 16px;
      font-size: 16pt;
      line-height: 1.95;
    }
    .book-header {
      text-align: center;
      margin-bottom: 28px;
      padding-bottom: 18px;
      border-bottom: 1px solid #d5cebe;
    }
    .book-meta {
      font-size: 10.5pt;
      color: #5b6778;
      margin-top: 6px;
    }
    h1 { font-size: 22pt; text-align: center; margin: 0 0 10px; line-height: 1.35; }
    h2 { font-size: 15pt; text-align: center; margin: 28px 0 14px; color: #9c2f36; }
    p { margin: 0 0 14pt; text-align: justify; }
    .book-footer {
      margin-top: 36px;
      padding-top: 12px;
      border-top: 1px solid #e5dfd2;
      text-align: center;
      font-size: 9.5pt;
      color: #778294;
    }
  </style>
</head>
<body>
  <div class="book-header">
    <div>কথামহল · বাংলা গল্প সংকলন</div>
    ${metaParts.length ? `<div class="book-meta">${escapeHtml(metaParts.join(" · "))}</div>` : ""}
  </div>
  ${rendered}
  <div class="book-footer">শব্দ সংখ্যা: ${toBn(countBanglaWords(body))} · কথামহল বাংলা স্টুডিও</div>
  <script>
    window.onload = () => setTimeout(() => window.print(), 450);
  </script>
</body>
</html>`);
    printWin.document.close();
  }

  async function synthesizeCurrentStoryAudio() {
    if (!state.currentStory.trim()) return;
    el.synthesizeAudioBtn.disabled = true;
    el.synthesizeAudioBtn.textContent = "অডিও তৈরি হচ্ছে...";
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: state.currentStory,
          voice: el.ttsVoiceSelect.value || "nabanita",
          rate: el.ttsRateSelect.value || "+0%",
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "বাংলা অডিও তৈরি ব্যর্থ হয়েছে");
      }
      const blob = await res.blob();
      if (state.audioObjectUrl) URL.revokeObjectURL(state.audioObjectUrl);
      state.audioObjectUrl = URL.createObjectURL(blob);
      el.storyAudioPlayer.src = state.audioObjectUrl;
      el.storyAudioPlayer.classList.remove("is-hidden");
      el.downloadAudioLink.href = state.audioObjectUrl;
      el.downloadAudioLink.download = `${(el.titleInput.value.trim() || state.selectedCategory || "story").replace(/\s+/g, "_")}.mp3`;
      el.downloadAudioLink.classList.remove("is-hidden");
      el.storyAudioPlayer.play().catch(() => {});
      showToast("বাংলা অডিও তৈরি হয়েছে — শুনুন!");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      el.synthesizeAudioBtn.disabled = false;
      el.synthesizeAudioBtn.textContent = "অডিও তৈরি ও শুনুন";
    }
  }

  function populateDatasetCategoryList() {
    el.dsCategoryDatalist.innerHTML = state.categories
      .map((c) => `<option value="${escapeHtml(c)}"></option>`)
      .join("");
    if (!el.dsCatInput.value && state.categories[0]) {
      el.dsCatInput.value = state.categories[0];
    }
    if (!el.trainStoryCat.value && state.categories[0]) {
      el.trainStoryCat.value = state.categories[0];
    }
    const prevFilter = el.trainCategoryFilter.value;
    const dsCats = Object.keys(state.datasetStats?.categories || {});
    const filterCats = dsCats.length ? dsCats : state.categories;
    el.trainCategoryFilter.innerHTML =
      `<option value="">সব ক্যাটাগরি একসাথে</option>` +
      filterCats.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
    if (filterCats.includes(prevFilter)) el.trainCategoryFilter.value = prevFilter;
  }

  /* ==================== TRAIN STUDIO ==================== */
  function formatDurationBn(seconds) {
    const s = Math.max(0, Number(seconds) || 0);
    const mins = Math.floor(s / 60);
    const rem = s % 60;
    if (mins === 0) return `${toBn(rem)} সে.`;
    return `${toBn(mins)} মি. ${toBn(rem)} সে.`;
  }

  const TRAIN_STATUS_LABELS = {
    idle: "প্রস্তুত",
    running: "ট্রেইনিং চলছে",
    completed: "সম্পন্ন",
    failed: "ত্রুটি",
    stopped: "বন্ধ করা হয়েছে",
  };

  const PHASE_ORDER = ["tokenizer", "model", "training", "saving", "completed"];

  function renderTrainStatus() {
    const t = state.trainStatus || { status: "idle", phase: "idle", message: "ট্রেইনিংয়ের জন্য প্রস্তুত", logs: [] };
    const isRunning = t.status === "running";
    const isCompleted = t.status === "completed";
    const isFailed = t.status === "failed";

    el.trainNavDot.classList.toggle("is-hidden", !isRunning);
    el.startTrainBtn.classList.toggle("is-hidden", isRunning);
    el.stopTrainBtn.classList.toggle("is-hidden", !isRunning);

    el.trainStatusBadge.textContent = TRAIN_STATUS_LABELS[t.status] || t.status;
    el.trainStatusBadge.className = "train-status-badge";
    if (isRunning) el.trainStatusBadge.classList.add("is-running");
    if (isCompleted) el.trainStatusBadge.classList.add("is-completed");
    if (isFailed) el.trainStatusBadge.classList.add("is-failed");

    // Update 4 phase step pills
    const activePhaseIdx = PHASE_ORDER.indexOf(t.phase || "idle");
    el.trainPhaseSteps.forEach((pill) => {
      const idx = PHASE_ORDER.indexOf(pill.dataset.phase);
      pill.classList.toggle("is-done", isCompleted || (activePhaseIdx > idx && idx >= 0));
      pill.classList.toggle("is-active", isRunning && activePhaseIdx === idx);
    });

    el.trainStatusMessage.textContent = t.message || "";
    const pct = Number(t.percent || 0);
    el.trainProgressFill.style.width = `${pct}%`;
    el.trainProgressFill.classList.toggle("is-animated", isRunning);
    el.trainProgressFill.classList.toggle("is-done", isCompleted);
    el.trainProgressPct.textContent = `${toBn(pct)}%`;

    const etaText =
      isRunning && t.eta_seconds != null
        ? `বাকি সময় ~${formatDurationBn(t.eta_seconds)}`
        : isRunning
        ? "বাকি সময় হিসাব হচ্ছে..."
        : isCompleted
        ? "সম্পন্ন!"
        : "";
    el.trainEtaLine.textContent = etaText;
    el.trainEtaCardVal.textContent =
      isRunning && t.eta_seconds != null
        ? `~${formatDurationBn(t.eta_seconds)}`
        : isRunning
        ? "হিসাব হচ্ছে..."
        : isCompleted
        ? "০ সে."
        : "—";

    const stepDisplay = t.total_substeps
      ? `${toBn(t.step || 0)}/${toBn(t.total_steps || 0)} (${toBn(t.substep || 0)}/${toBn(t.total_substeps)})`
      : `${toBn(t.step || 0)} / ${toBn(t.total_steps || 0)}`;
    el.trainStepVal.textContent = stepDisplay;
    el.trainLossVal.textContent = t.loss !== null && t.loss !== undefined ? String(t.loss) : "—";
    el.trainEvalLossVal.textContent = t.eval_loss !== null && t.eval_loss !== undefined ? String(t.eval_loss) : "—";
    el.trainElapsedVal.textContent = formatDurationBn(t.elapsed_seconds || 0);

    el.trainReadyCallout.classList.toggle("is-hidden", !isCompleted || !t.output_dir);

    // Render Multi-Train Queue
    const queue = t.queue || [];
    el.queueCountSpan.textContent = toBn(queue.length);
    const hasPending = queue.some((q) => q.status === "queued");
    el.runQueueBtn.classList.toggle("is-hidden", !hasPending || isRunning);
    if (!queue.length) {
      el.trainQueueList.innerHTML = `<div class="queue-empty">একাধিক মডেল বা ক্যাটাগরি একসাথে ট্রেইন করতে "+ কিউতে যোগ করুন" চাপুন।</div>`;
    } else {
      const qLabels = { queued: "অপেক্ষমান", running: "চলছে", completed: "সম্পন্ন", failed: "ত্রুটি", stopped: "বন্ধ" };
      el.trainQueueList.innerHTML = "";
      queue.forEach((item, idx) => {
        const row = document.createElement("div");
        row.className = `queue-item${item.status === "running" ? " is-running" : ""}${item.status === "completed" ? " is-completed" : ""}`;
        row.innerHTML = `
          <div class="queue-item-info">
            <span class="queue-item-title">${toBn(idx + 1)}. ${escapeHtml(item.adapter_name)}</span>
            <span class="queue-item-sub">${escapeHtml(item.category_filter || "সব ক্যাটাগরি")} · ${escapeHtml(item.speed_mode)} · ${toBn(item.epochs)} epoch</span>
          </div>
          <div class="queue-item-right">
            <span class="train-status-badge${item.status === "running" ? " is-running" : ""}${item.status === "completed" ? " is-completed" : ""}${item.status === "failed" ? " is-failed" : ""}">${qLabels[item.status] || item.status}</span>
            ${item.status !== "running" ? `<button class="icon-btn icon-btn-sm queue-del-btn" type="button" title="সরান">×</button>` : ""}
          </div>
        `;
        const delBtn = row.querySelector(".queue-del-btn");
        if (delBtn) {
          delBtn.addEventListener("click", async () => {
            const res = await fetch(`/api/train/queue/${encodeURIComponent(item.id)}`, { method: "DELETE" });
            if (res.ok) {
              const data = await res.json();
              state.trainStatus = data.train_status;
              renderTrainStatus();
            }
          });
        }
        el.trainQueueList.appendChild(row);
      });
    }

    // Update global sticky top progress banner (visible across all tabs!)
    const showGlobal = isRunning || ((isCompleted || isFailed) && !state.trainBannerDismissed);
    const displayPct = (t.queue_total || 0) > 1 ? Number(t.overall_percent || pct) : pct;
    const queuePrefix = (t.queue_total || 0) > 1 ? `কিউ ${toBn(t.queue_index || 1)}/${toBn(t.queue_total)} · ` : "";
    el.globalTrainBanner.classList.toggle("is-hidden", !showGlobal);
    el.globalTrainBanner.classList.toggle("is-completed", isCompleted);
    el.globalTrainBanner.classList.toggle("is-failed", isFailed);
    el.globalTrainDot.classList.toggle("is-hidden", !isRunning);
    el.globalTrainTitle.textContent = isRunning
      ? `${queuePrefix}ট্রেইনিং চলছে (${t.adapter_name || "LoRA"})`
      : isCompleted
      ? `${queuePrefix}ট্রেইনিং সম্পন্ন (${t.adapter_name || "LoRA"})`
      : "ট্রেইনিং ত্রুটি";
    el.globalTrainMsg.textContent = t.message || "";
    el.globalTrainFill.style.width = `${displayPct}%`;
    el.globalTrainFill.classList.toggle("is-animated", isRunning);
    el.globalTrainFill.classList.toggle("is-done", isCompleted);
    el.globalTrainPct.textContent = `${toBn(displayPct)}%`;
    el.globalTrainEta.textContent = etaText;
    el.globalTrainStopBtn.classList.toggle("is-hidden", !isRunning);
    el.globalTrainDismissBtn.classList.toggle("is-hidden", isRunning);

    if (t.logs && t.logs.length > 0) {
      el.trainLogConsole.textContent = t.logs.join("\n");
      el.trainLogConsole.scrollTop = el.trainLogConsole.scrollHeight;
    }

    if (isRunning) {
      state.trainBannerDismissed = false;
      startTrainPolling();
    } else {
      stopTrainPolling();
    }
  }

  function renderTrainedAdapters() {
    const items = state.trainedAdapters || [];
    if (!items.length) {
      el.trainedAdaptersList.innerHTML = `<p class="panel-note" style="margin:0;">এখনো কোনো ট্রেইন করা LoRA অ্যাডাপ্টার নেই। উপরের ফর্ম থেকে প্রথম মডেল ট্রেইন করুন।</p>`;
      return;
    }

    el.trainedAdaptersList.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "adapter-card";
      const lossTxt = item.train_loss != null ? `Train Loss: ${item.train_loss}` : "";
      const evalTxt = item.eval_loss != null ? ` · Eval: ${item.eval_loss}` : "";
      card.innerHTML = `
        <div class="adapter-card-head">
          <span class="adapter-name">${escapeHtml(item.name)}</span>
          <span class="active-genre-tag">${escapeHtml(item.prompt_format || "chat")}</span>
        </div>
        <div class="adapter-meta">
          <div>Base: ${escapeHtml(item.base_model || "auto")}</div>
          <div>${lossTxt}${evalTxt}${item.train_samples ? ` · ${toBn(item.train_samples)}টি গল্প` : ""}</div>
        </div>
        <div>
          <button class="btn-secondary btn-sm load-adapter-quick-btn" type="button">স্টুডিওতে লোড করুন</button>
        </div>
      `;
      card.querySelector(".load-adapter-quick-btn").addEventListener("click", () => {
        quickLoadAdapter(item.base_model || "", item.path, item.prompt_format || "chat");
      });
      el.trainedAdaptersList.appendChild(card);
    });
  }

  async function quickLoadAdapter(baseModel, adapterPath, promptFormat) {
    showToast("ট্রেইন করা মডেল লোড হচ্ছে...");
    try {
      const res = await fetch("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          backend: "transformers",
          base_model: baseModel,
          adapter_path: adapterPath,
          prompt_format: promptFormat,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "মডেল লোড ব্যর্থ হয়েছে");
      state.model = data.model;
      updateModelStatusUI();
      showToast("নতুন ট্রেইন করা মডেল লোড হয়েছে!");
      switchView("studio");
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function pollTrainStatus() {
    try {
      const res = await fetch("/api/train/status");
      if (!res.ok) return;
      const data = await res.json();
      const prevStatus = state.trainStatus?.status;
      state.trainStatus = data.train_status;
      state.trainedAdapters = data.trained_adapters || [];
      renderTrainStatus();
      renderTrainedAdapters();
      if (data.ingest_status) renderIngestStatus(data.ingest_status);
      if (data.adapters) populateDiscoveredModels(data.adapters, undefined);
      if (prevStatus === "running" && state.trainStatus.status === "completed") {
        showToast("ট্রেইনিং সম্পন্ন হয়েছে! এখন নতুন মডেলটি লোড করে গল্প লিখুন।");
      }
    } catch (_) {}
  }

  function startTrainPolling() {
    if (state.trainPollTimer) return;
    state.trainPollTimer = setInterval(pollTrainStatus, 1200);
  }

  function stopTrainPolling() {
    if (state.trainPollTimer) {
      clearInterval(state.trainPollTimer);
      state.trainPollTimer = null;
    }
  }

  /* ==================== YOUTUBE / AUDIO / BULK TEXT INGEST ==================== */
  function updateTrainStoryWordCount() {
    const words = countBanglaWords(el.trainStoryTextBox.value);
    el.trainStoryWordCount.textContent = `${toBn(words)} শব্দ`;
  }

  function renderIngestStatus(info) {
    if (!info || info.status === "idle") {
      el.ingestProgressBox.classList.add("is-hidden");
      stopIngestPolling();
      return;
    }
    const isRunning = info.status === "running";
    el.ingestProgressBox.classList.remove("is-hidden");
    el.extractYoutubeBtn.disabled = isRunning;
    el.extractAudioBtn.disabled = isRunning;

    const pct = Number(info.percent || 0);
    el.ingestProgressFill.style.width = `${pct}%`;
    el.ingestProgressPct.textContent = `${toBn(pct)}%`;
    el.ingestProgressMsg.textContent = info.message || "";

    if (isRunning) {
      startIngestPolling();
      return;
    }

    stopIngestPolling();
    if (info.status === "completed" && info.result) {
      const key = `${info.result.title || ""}:${info.result.word_count || 0}`;
      if (key !== state.ingestLastResultKey) {
        state.ingestLastResultKey = key;
        if (info.result.title && !el.trainStoryTitle.value.trim()) {
          el.trainStoryTitle.value = info.result.title;
        }
        el.trainStoryTextBox.value = info.result.text || "";
        updateTrainStoryWordCount();
        showToast(`অডিও থেকে ${toBn(info.result.word_count || 0)} বাংলা শব্দ এসেছে — নিচে দেখে সেভ করুন!`);
      }
    } else if (info.status === "failed" && info.error) {
      showToast(info.error, true);
    }
  }

  async function pollIngestStatus() {
    try {
      const res = await fetch("/api/ingest/status");
      if (!res.ok) return;
      const data = await res.json();
      renderIngestStatus(data.ingest_status);
    } catch (_) {}
  }

  function startIngestPolling() {
    if (state.ingestPollTimer) return;
    state.ingestPollTimer = setInterval(pollIngestStatus, 1800);
  }

  function stopIngestPolling() {
    if (state.ingestPollTimer) {
      clearInterval(state.ingestPollTimer);
      state.ingestPollTimer = null;
    }
  }

  async function saveTrainHubStories() {
    const category = el.trainStoryCat.value.trim();
    const rawText = el.trainStoryTextBox.value.trim();
    if (!category || !rawText) {
      showToast("আগে ক্যাটাগরি এবং বাংলা গল্পের টেক্সট দিন", true);
      return false;
    }

    el.saveTrainTextBtn.disabled = true;
    el.saveAndTrainBtn.disabled = true;
    try {
      const res = await fetch("/api/dataset/add-bulk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category,
          raw_text: rawText,
          title: el.trainStoryTitle.value.trim(),
          tone: el.trainStoryTone.value.trim(),
          split_long: el.trainSplitLongChk.checked,
          target_chunk_words: 450,
          auto_prepare: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "গল্প সংরক্ষণ করা যায়নি");

      state.datasetStats = data.dataset_stats || state.datasetStats;
      state.categories = data.categories || state.categories;
      state.tones = data.tones || state.tones;
      renderCategories();
      renderTones();
      renderDataset();
      populateDatasetCategoryList();

      el.trainStoryTextBox.value = "";
      el.trainStoryTitle.value = "";
      updateTrainStoryWordCount();
      showToast(
        `${toBn(data.saved.saved_count)}টি গল্প (${toBn(data.saved.total_words)} শব্দ) ডেটাসেটে সেভ ও প্রস্তুত হয়েছে!`
      );
      return true;
    } catch (err) {
      showToast(err.message, true);
      return false;
    } finally {
      el.saveTrainTextBtn.disabled = false;
      el.saveAndTrainBtn.disabled = false;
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
      state.ttsVoices = data.tts_voices || [];
      state.stories = data.stories || [];
      state.datasetStats = data.dataset_stats || null;
      state.trainStatus = data.train_status || null;
      state.trainedAdapters = data.trained_adapters || [];

      el.ttsVoiceSelect.innerHTML = state.ttsVoices
        .map((v) => `<option value="${escapeHtml(v.key)}">${escapeHtml(v.label)}</option>`)
        .join("");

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
      populateDatasetCategoryList();
      renderTrainStatus();
      renderTrainedAdapters();
      if (data.ingest_status) renderIngestStatus(data.ingest_status);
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

  // Output Script Toggle (Bangla / Banglish)
  el.outputScriptTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.outputScript = btn.dataset.script || "bangla";
      el.outputScriptTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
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
  el.continueBtn.addEventListener("click", () => runGeneration({ continueExisting: true, nextChapter: false }));
  el.nextChapterBtn.addEventListener("click", () => runGeneration({ continueExisting: true, nextChapter: true }));
  el.stopBtn.addEventListener("click", stopGeneration);
  el.clearStoryBtn.addEventListener("click", () => {
    if (state.editMode) toggleEditMode(false);
    el.audioBar.classList.add("is-hidden");
    updateStoryDisplay("");
  });
  el.listenBtn.addEventListener("click", () => {
    el.audioBar.classList.toggle("is-hidden");
  });
  el.closeAudioBarBtn.addEventListener("click", () => {
    el.storyAudioPlayer.pause();
    el.audioBar.classList.add("is-hidden");
  });
  el.synthesizeAudioBtn.addEventListener("click", synthesizeCurrentStoryAudio);
  el.exportPdfBtn.addEventListener("click", () => {
    openBanglaBookPdf({
      title: el.titleInput.value.trim(),
      category: state.selectedCategory,
      tone: state.selectedTone,
      characters: el.charactersInput.value.trim(),
      setting: el.settingInput.value.trim(),
      body: state.currentStory,
    });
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
          characters: el.charactersInput.value.trim(),
          setting: el.settingInput.value.trim(),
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
    el.charactersInput.value = d.characters || "";
    el.settingInput.value = d.setting || "";
    renderCategories();
    updateStoryDisplay(d.body || "");
    switchView("studio");
    showToast("গল্পটি স্টুডিওতে খোলা হয়েছে — চাইলে এখান থেকেই চালিয়ে যান");
  });

  el.libraryPdfBtn.addEventListener("click", () => {
    if (!state.selectedStoryData) return;
    const d = state.selectedStoryData;
    openBanglaBookPdf({
      title: d.title,
      category: d.category,
      tone: d.tone,
      characters: d.characters,
      setting: d.setting,
      body: d.body,
    });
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

  // Dataset Editor Actions
  el.dsStoryInput.addEventListener("input", () => {
    const words = countBanglaWords(el.dsStoryInput.value);
    el.dsEditorWordCount.textContent = `${toBn(words)} শব্দ`;
  });

  el.addDatasetStoryBtn.addEventListener("click", async () => {
    const story = el.dsStoryInput.value.trim();
    const category = el.dsCatInput.value.trim();
    if (!category || !story) {
      showToast("ক্যাটাগরি এবং বাংলা গল্প উভয়ই লিখুন", true);
      return;
    }
    el.addDatasetStoryBtn.disabled = true;
    el.addDatasetStoryBtn.textContent = "সংরক্ষণ হচ্ছে...";
    try {
      const res = await fetch("/api/dataset/add-story", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category,
          title: el.dsTitleInput.value.trim(),
          tone: el.dsToneInput.value.trim(),
          tags: el.dsTagsInput.value.trim(),
          premise: el.dsPremiseInput.value.trim(),
          story,
          auto_prepare: el.dsAutoPrepareChk.checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "গল্প যোগ করা যায়নি");

      state.datasetStats = data.dataset_stats || state.datasetStats;
      state.categories = data.categories || state.categories;
      state.tones = data.tones || state.tones;
      renderCategories();
      renderTones();
      renderDataset();
      populateDatasetCategoryList();

      el.dsTitleInput.value = "";
      el.dsPremiseInput.value = "";
      el.dsStoryInput.value = "";
      el.dsEditorWordCount.textContent = "০ শব্দ";
      showToast(`গল্পটি data/raw/-এ যোগ হয়েছে (${toBn(data.saved.word_count)} শব্দ)`);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      el.addDatasetStoryBtn.disabled = false;
      el.addDatasetStoryBtn.textContent = "ডেটাসেটে গল্প যোগ করুন";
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

  // Story Ingest Hub Events (Text / YouTube / Audio)
  el.ingestSourceTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const src = btn.dataset.source;
      el.ingestSourceTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
      el.ingestPaneYoutube.classList.toggle("is-hidden", src !== "youtube");
      el.ingestPaneAudio.classList.toggle("is-hidden", src !== "audio");
    });
  });

  el.ytModeSelect.addEventListener("change", () => {
    el.ytWhisperModelSelect.classList.toggle("is-hidden", el.ytModeSelect.value === "subtitles");
  });

  el.trainStoryTextBox.addEventListener("input", updateTrainStoryWordCount);

  el.extractYoutubeBtn.addEventListener("click", async () => {
    const url = el.ytUrlInput.value.trim();
    if (!url) {
      showToast("একটি YouTube লিংক পেস্ট করুন", true);
      return;
    }
    state.ingestLastResultKey = "";
    el.extractYoutubeBtn.disabled = true;
    try {
      const res = await fetch("/api/ingest/youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          mode: el.ytModeSelect.value,
          whisper_model: el.ytWhisperModelSelect.value,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "YouTube থেকে অডিও আনা যায়নি");
      if (data.model) {
        state.model = data.model;
        updateModelStatusUI();
      }
      renderIngestStatus(data.ingest_status);
      showToast("YouTube অডিও প্রসেসিং শুরু হয়েছে...");
    } catch (err) {
      showToast(err.message, true);
      el.extractYoutubeBtn.disabled = false;
    }
  });

  el.extractAudioBtn.addEventListener("click", async () => {
    const fileList = el.audioFileInput.files;
    if (!fileList || fileList.length === 0) {
      showToast("আগে এক বা একাধিক অডিও ফাইল নির্বাচন করুন (.mp3, .m4a, .wav)", true);
      return;
    }
    state.ingestLastResultKey = "";
    el.extractAudioBtn.disabled = true;
    try {
      const form = new FormData();
      Array.from(fileList).forEach((f) => form.append("files", f));
      form.append("whisper_model", el.audioWhisperModelSelect.value);
      const res = await fetch("/api/ingest/audio", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "অডিও ফাইল ট্রান্সক্রাইব করা যায়নি");
      if (data.model) {
        state.model = data.model;
        updateModelStatusUI();
      }
      renderIngestStatus(data.ingest_status);
      showToast(`${toBn(fileList.length)}টি অডিও ফাইল থেকে বাংলা টেক্সট তৈরি শুরু হয়েছে...`);
    } catch (err) {
      showToast(err.message, true);
      el.extractAudioBtn.disabled = false;
    }
  });

  el.saveTrainTextBtn.addEventListener("click", saveTrainHubStories);

  el.saveAndTrainBtn.addEventListener("click", async () => {
    const ok = await saveTrainHubStories();
    if (ok) {
      el.startTrainBtn.click();
    }
  });

  // Train Studio Events
  const SPEED_UI_DEFAULTS = {
    turbo: { seqLen: "512", loraR: "8", lr: "0.0003", gradAccum: "2" },
    balanced: { seqLen: "512", loraR: "16", lr: "0.0002", gradAccum: "4" },
    deep: { seqLen: "768", loraR: "16", lr: "0.0002", gradAccum: "8" },
  };

  function collectTrainPayload(overrides = {}) {
    return {
      adapter_name: el.trainAdapterName.value.trim() || "my-bangla-v1",
      base_model: el.trainBaseModel.value.trim() || "Qwen/Qwen2.5-0.5B-Instruct",
      prompt_format: el.trainPromptFormat.value,
      speed_mode: state.trainSpeedMode || "turbo",
      category_filter: el.trainCategoryFilter.value || "",
      epochs: Number(el.trainEpochs.value) || 3,
      max_seq_length: Number(el.trainSeqLen.value) || 384,
      learning_rate: Number(el.trainLr.value) || 3e-4,
      lora_r: Number(el.trainLoraR.value) || 8,
      grad_accum: Number(el.trainGradAccum.value) || 2,
      seed: Number(el.trainSeed.value) || 42,
      smoke_test: el.trainSmokeTestChk.checked,
      auto_prepare: el.trainAutoPrepareChk.checked,
      ...overrides,
    };
  }

  function bumpAdapterNameSuffix() {
    const cur = el.trainAdapterName.value.trim() || "my-bangla-v1";
    const m = cur.match(/^(.*?)(\d+)$/);
    el.trainAdapterName.value = m ? `${m[1]}${Number(m[2]) + 1}` : `${cur}-2`;
  }

  el.trainSpeedTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.speed || "turbo";
      state.trainSpeedMode = mode;
      el.trainSpeedTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
      const d = SPEED_UI_DEFAULTS[mode];
      if (d) {
        el.trainSeqLen.value = d.seqLen;
        el.trainLoraR.value = d.loraR;
        el.trainLr.value = d.lr;
        el.trainGradAccum.value = d.gradAccum;
      }
    });
  });

  document.querySelectorAll(".train-preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.trainBaseModel.value = btn.dataset.model || "";
      el.trainPromptFormat.value = btn.dataset.format || "chat";
    });
  });

  el.startTrainBtn.addEventListener("click", async () => {
    el.startTrainBtn.disabled = true;
    try {
      const res = await fetch("/api/train/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectTrainPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "ট্রেইনিং শুরু করা যায়নি");

      state.trainStatus = data.train_status;
      if (data.model) {
        state.model = data.model;
        updateModelStatusUI();
      }
      if (data.dataset_stats) {
        state.datasetStats = data.dataset_stats;
        renderDataset();
      }
      state.trainBannerDismissed = false;
      renderTrainStatus();
      el.trainMonitorCard.scrollIntoView({ behavior: "smooth", block: "center" });
      showToast("টার্বো ট্রেইনিং শুরু হয়েছে — উপরে লাইভ % ও বাকি সময় দেখুন");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      el.startTrainBtn.disabled = false;
    }
  });

  el.addToQueueBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/train/queue/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectTrainPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "কিউতে যোগ করা যায়নি");
      state.trainStatus = data.train_status;
      renderTrainStatus();
      bumpAdapterNameSuffix();
      showToast("মডেলটি মাল্টি-ট্রেইন কিউতে যোগ হয়েছে!");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.queueAllCategoriesBtn.addEventListener("click", async () => {
    const cats = Object.keys(state.datasetStats?.categories || {});
    if (!cats.length) {
      showToast("আগে ডেটাসেট প্রস্তুত করুন যাতে ক্যাটাগরিগুলো পাওয়া যায়", true);
      return;
    }
    try {
      for (let i = 0; i < cats.length; i++) {
        const payload = collectTrainPayload({
          adapter_name: `cat-${i + 1}-${state.trainSpeedMode}`,
          category_filter: cats[i],
        });
        const res = await fetch("/api/train/queue/add", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (res.ok) {
          const data = await res.json();
          state.trainStatus = data.train_status;
        }
      }
      renderTrainStatus();
      showToast(`সবগুলো ${toBn(cats.length)}টি ক্যাটাগরির আলাদা মডেল কিউতে যোগ হয়েছে!`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.runQueueBtn.addEventListener("click", async () => {
    el.runQueueBtn.disabled = true;
    try {
      const res = await fetch("/api/train/queue/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_prepare: el.trainAutoPrepareChk.checked, jobs: [] }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "কিউ শুরু করা যায়নি");
      state.trainStatus = data.train_status;
      if (data.model) {
        state.model = data.model;
        updateModelStatusUI();
      }
      state.trainBannerDismissed = false;
      renderTrainStatus();
      el.trainMonitorCard.scrollIntoView({ behavior: "smooth", block: "center" });
      showToast("মাল্টি-ট্রেইন কিউ শুরু হয়েছে — একের পর এক সবগুলো ট্রেইন হবে!");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      el.runQueueBtn.disabled = false;
    }
  });

  el.clearQueueBtn.addEventListener("click", async () => {
    const res = await fetch("/api/train/queue/clear", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      state.trainStatus = data.train_status;
      renderTrainStatus();
    }
  });

  el.stopTrainBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/train/stop", { method: "POST" });
      const data = await res.json();
      state.trainStatus = data.train_status;
      state.trainedAdapters = data.trained_adapters || state.trainedAdapters;
      renderTrainStatus();
      renderTrainedAdapters();
      if (data.ingest_status) renderIngestStatus(data.ingest_status);
      showToast("ট্রেইনিং থামানো হয়েছে");
    } catch (_) {}
  });

  el.loadFinishedAdapterBtn.addEventListener("click", () => {
    const t = state.trainStatus;
    if (!t || !t.output_dir) return;
    quickLoadAdapter(t.base_model || "", t.output_dir, t.prompt_format || "chat");
  });

  el.refreshAdaptersBtn.addEventListener("click", pollTrainStatus);

  el.globalTrainViewBtn.addEventListener("click", () => {
    switchView("train");
    setTimeout(() => el.trainMonitorCard.scrollIntoView({ behavior: "smooth", block: "center" }), 60);
  });
  el.globalTrainStopBtn.addEventListener("click", () => el.stopTrainBtn.click());
  el.globalTrainDismissBtn.addEventListener("click", () => {
    state.trainBannerDismissed = true;
    el.globalTrainBanner.classList.add("is-hidden");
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
