/**
 * DeepSuggest Frontend Application
 * Supports Hybrid Search (BM25 + kNN), Compare Mode (Keyword vs Semantic),
 * Brand Faceted Filtering, Sort Selection, Live Autocomplete Suggestions,
 * NLP Query Parser filter chips, interactive price filtering, MMR recommendation
 * explainability, click deduplication, health status, and strict XSS protection.
 */

// === CONFIGURATION ===
const API_URL = (
    typeof window !== 'undefined' && window.DEEPSUGGEST_API_URL
        ? String(window.DEEPSUGGEST_API_URL)
        : 'http://localhost:8001'
).replace(/\/+$/, '');

const RESULTS_PER_PAGE = 20;
const DEFAULT_FUSION = 'linear';
const DEFAULT_ALPHA = '0.35';
const DEFAULT_RERANK = 'false';
const CLIENT_ID_STORAGE_KEY = 'deepsuggest_client_id';
const SUGGEST_DEBOUNCE_MS = 200;
const SUGGEST_MIN_LENGTH = 2;
const SUGGEST_SIZE = 8;

const SORT_LABELS = {
    relevance: 'Liên quan nhất',
    price_asc: 'Giá tăng dần',
    price_desc: 'Giá giảm dần',
    popular: 'Phổ biến nhất',
};

// Safe inline SVG placeholder (avoids 404 requests for missing placeholder.png)
const PLACEHOLDER_IMAGE =
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='220' viewBox='0 0 300 220'%3E" +
    "%3Crect width='300' height='220' fill='%23f1f5f9'/%3E" +
    "%3Cg fill='%2394a3b8'%3E" +
    "%3Crect x='110' y='68' width='80' height='58' rx='6' fill='none' stroke='%2394a3b8' stroke-width='4'/%3E" +
    "%3Ccircle cx='132' cy='90' r='6'/%3E" +
    "%3Cpath d='M116 118l20-18 14 13 14-13 20 18z'/%3E" +
    "%3C/g%3E" +
    "%3Ctext x='150' y='156' text-anchor='middle' font-family='Arial,sans-serif' font-size='13' fill='%2364748b'%3E" +
    "Kh%C3%B4ng%20c%C3%B3%20%E1%BA%A3nh%3C/text%3E%3C/svg%3E";

const PRICE_PRESETS = {
    '': { min: null, max: null, label: null },
    '0-5': { min: 0, max: 5_000_000, label: 'Dưới 5 triệu' },
    '5-10': { min: 5_000_000, max: 10_000_000, label: '5–10 triệu' },
    '10-15': { min: 10_000_000, max: 15_000_000, label: '10–15 triệu' },
    '15-20': { min: 15_000_000, max: 20_000_000, label: '15–20 triệu' },
    '20-30': { min: 20_000_000, max: 30_000_000, label: '20–30 triệu' },
    '30+': { min: 30_000_000, max: null, label: 'Trên 30 triệu' },
};

// === SECURITY HELPERS ===
/**
 * Escape HTML special characters to prevent XSS when inserting dynamic text.
 * @param {unknown} value
 * @returns {string}
 */
function escapeHtml(value) {
    if (value === null || value === undefined) return '';
    return String(value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

/**
 * Validate and sanitize an image URL.
 * Only allows http://, https://, safe relative paths, or falls back to PLACEHOLDER_IMAGE.
 * @param {unknown} url
 * @returns {string}
 */
function sanitizeUrl(url) {
    if (typeof url !== 'string') return PLACEHOLDER_IMAGE;
    const trimmed = url.trim();
    if (!trimmed) return PLACEHOLDER_IMAGE;

    if (/^https?:\/\//i.test(trimmed)) {
        try {
            const parsed = new URL(trimmed);
            if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
                return parsed.href;
            }
        } catch {
            return PLACEHOLDER_IMAGE;
        }
        return PLACEHOLDER_IMAGE;
    }

    // Allow root-relative paths but block protocol-relative URLs (//evil.com)
    if (trimmed.startsWith('/') && !trimmed.startsWith('//') && !trimmed.includes('..')) {
        return trimmed;
    }

    // Allow simple relative filenames/paths without schemes or traversal
    if (/^[a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)*$/.test(trimmed) && !trimmed.includes('..')) {
        return trimmed;
    }

    return PLACEHOLDER_IMAGE;
}

/**
 * Format product description safely: escape HTML first, then convert "; " to "<br>".
 * @param {unknown} description
 * @returns {string}
 */
function formatDescription(description) {
    const raw = description ? String(description).trim() : '';
    if (!raw) return 'Không có mô tả.';
    return raw
        .replace(/::\s*/g, ': ')
        .split(/\s*(?:;|\|)\s*/)
        .filter((part) => part.length > 0)
        .map(escapeHtml)
        .join('<br>');
}

/**
 * Escape a string for safe use inside CSS attribute selector.
 * @param {string} value
 * @returns {string}
 */
function escapeSelectorValue(value) {
    if (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') {
        return CSS.escape(value);
    }
    return String(value).replace(/["\\]/g, '\\$&');
}

// === CLIENT ID (CLICK DEDUPLICATION) ===
let memoryClientId = null;

/**
 * Get or generate a persistent client_id for click deduplication.
 * Falls back cleanly to an in-memory ID if localStorage is unavailable.
 * @returns {string}
 */
function getClientId() {
    if (memoryClientId) return memoryClientId;

    try {
        const stored = window.localStorage.getItem(CLIENT_ID_STORAGE_KEY);
        if (stored && stored.trim().length > 0) {
            memoryClientId = stored.trim();
            return memoryClientId;
        }
    } catch {
        // localStorage may be blocked in restricted/private contexts
    }

    let generated = '';
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
        generated = crypto.randomUUID();
    } else {
        generated = `ds-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
    }

    memoryClientId = generated;
    try {
        window.localStorage.setItem(CLIENT_ID_STORAGE_KEY, generated);
    } catch {
        // Ignore storage write errors
    }
    return memoryClientId;
}

// === GLOBAL STATE ===
let currentSearchMode = 'hybrid'; // 'hybrid' | 'compare'
let currentProductPage = 1;
let currentCategoryPage = 1;
let activeCategoryBrowse = '';
let activeBrandBrowse = '';
let isLoadingAllProducts = false;
let isLoadingCategory = false;
let searchRequestCounter = 0;
let modalRequestCounter = 0;
let brandRequestCounter = 0;
let suggestRequestCounter = 0;
let suggestDebounceTimer = null;
let currentSuggestions = [];
let activeSuggestIndex = -1;
let allCategories = [];
let allBrands = [];

let currentPriceFilter = {
    min: null,
    max: null,
    label: null,
    presetKey: '',
};

const currencyFormatter = new Intl.NumberFormat('vi-VN', {
    style: 'currency',
    currency: 'VND',
});

// === DOM REFERENCES (assigned on DOMContentLoaded) ===
let els = {};

// === FORMATTING HELPERS ===
function formatPrice(price) {
    if (typeof price === 'number' && Number.isFinite(price) && price > 0) {
        return currencyFormatter.format(price);
    }
    return 'Liên hệ';
}

function formatPriceRangeLabel(min, max) {
    const toShortMillion = (value) => {
        const m = value / 1_000_000;
        return Number.isInteger(m) ? `${m}tr` : `${m.toFixed(1).replace(/\.0$/, '')}tr`;
    };
    if (min !== null && max !== null) return `${toShortMillion(min)}–${toShortMillion(max)}`;
    if (min !== null) return `Từ ${toShortMillion(min)}`;
    if (max !== null) return `Dưới ${toShortMillion(max)}`;
    return '';
}

/**
 * Derive a clear popularity/interest tier from click count (never misrepresented as star reviews).
 * @param {number} count
 * @returns {{ label: string, tierClass: string, icon: string }}
 */
function getPopularityInfo(count) {
    const safeCount = Number.isFinite(count) && count > 0 ? Math.floor(count) : 0;
    if (safeCount >= 50) return { label: 'Rất phổ biến', tierClass: 'pop-hot', icon: 'fa-fire' };
    if (safeCount >= 20) return { label: 'Nổi bật', tierClass: 'pop-high', icon: 'fa-fire-flame-curved' };
    if (safeCount >= 5) return { label: 'Được quan tâm', tierClass: 'pop-mid', icon: 'fa-eye' };
    if (safeCount > 0) return { label: 'Có lượt xem', tierClass: 'pop-low', icon: 'fa-eye' };
    return { label: 'Chưa có lượt xem', tierClass: 'pop-none', icon: 'fa-eye' };
}

function createPopularityHTML(count, compact = false) {
    const safeCount = Number.isFinite(count) && count > 0 ? Math.floor(count) : 0;
    const info = getPopularityInfo(safeCount);
    if (compact) {
        return `
            <div class="card-popularity compact ${info.tierClass}" title="Lượt quan tâm (dựa trên lượt xem chi tiết)">
                <i class="fas ${info.icon}" aria-hidden="true"></i>
                <span class="popularity-count">${safeCount} lượt quan tâm</span>
            </div>
        `;
    }
    return `
        <div class="card-popularity ${info.tierClass}" title="Mức độ phổ biến dựa trên lượt xem chi tiết (không phải điểm đánh giá người dùng)">
            <span class="popularity-badge"><i class="fas ${info.icon}" aria-hidden="true"></i> ${escapeHtml(info.label)}</span>
            <span class="popularity-count"><span class="count-num">${safeCount}</span> lượt quan tâm</span>
        </div>
    `;
}

// === API ERROR HELPER ===
async function createApiError(response, defaultMessage = 'Có lỗi xảy ra') {
    let detail = defaultMessage;
    try {
        const contentType = response.headers.get('content-type') || '';
        if (contentType.includes('application/json')) {
            const errData = await response.json();
            detail = errData.detail || errData.message || detail;
        } else {
            const text = await response.text();
            if (text) detail = text.slice(0, 200);
        }
    } catch {
        // Keep default message
    }
    const statusText = response.statusText ? ` (${response.statusText})` : '';
    return new Error(`Lỗi API ${response.status}${statusText}: ${detail}`);
}

// === NORMALIZATION & CARD RENDERING ===
function normalizeProductItem(item) {
    if (!item || typeof item !== 'object') return null;

    const hasNestedProduct = item.product && typeof item.product === 'object';
    const product = hasNestedProduct ? item.product : item;
    const docId = item._id || product.id || null;

    if (!docId || !product) return null;

    return {
        docId: String(docId),
        product,
        score: typeof item.score === 'number' && Number.isFinite(item.score) ? item.score : null,
        bm25Rank: typeof item.bm25_rank === 'number' ? item.bm25_rank : null,
        knnRank: typeof item.knn_rank === 'number' ? item.knn_rank : null,
        bm25Score: typeof item.bm25_score === 'number' && Number.isFinite(item.bm25_score) ? item.bm25_score : null,
        knnScore: typeof item.knn_score === 'number' && Number.isFinite(item.knn_score) ? item.knn_score : null,
        rerankScore: typeof item.rerank_score === 'number' && Number.isFinite(item.rerank_score) ? item.rerank_score : null,
        explanation: typeof item.explanation === 'string' && item.explanation.trim() ? item.explanation.trim() : null,
    };
}

/**
 * Create safe HTML for a product card.
 * @param {object} rawItem
 * @param {'default'|'hybrid'|'semantic'|'keyword'} variant
 * @returns {string}
 */
function createProductCardHTML(rawItem, variant = 'default') {
    const normalized = normalizeProductItem(rawItem);
    if (!normalized) {
        return '<div class="product-card error-card"><p class="message">Dữ liệu sản phẩm không hợp lệ</p></div>';
    }

    const { docId, product, score, bm25Rank, knnRank, bm25Score, knnScore, rerankScore, explanation } = normalized;
    const safeDocId = escapeHtml(docId);
    const safeName = escapeHtml(product.name || 'Không rõ tên');
    const safeCategory = escapeHtml(product.category || 'Khác');
    const rawBrand = typeof product.brand === 'string' ? product.brand.trim() : '';
    const brandBadgeHTML = rawBrand
        ? `<span class="brand" title="Hãng sản xuất: ${escapeHtml(rawBrand)}">${escapeHtml(rawBrand)}</span>`
        : '';
    const specBadges = [];
    if (typeof product.ram_gb === 'number' && Number.isFinite(product.ram_gb) && product.ram_gb > 0) {
        specBadges.push(`<span class="brand" title="Bộ nhớ RAM">${escapeHtml(product.ram_gb)}GB RAM</span>`);
    }
    if (typeof product.storage_gb === 'number' && Number.isFinite(product.storage_gb) && product.storage_gb > 0) {
        const storageLabel = product.storage_gb >= 1024 && product.storage_gb % 1024 === 0
            ? `${product.storage_gb / 1024}TB`
            : `${product.storage_gb}GB`;
        specBadges.push(`<span class="brand" title="Dung lượng lưu trữ">${escapeHtml(storageLabel)}</span>`);
    }
    if (typeof product.screen_inch === 'number' && Number.isFinite(product.screen_inch) && product.screen_inch > 0) {
        specBadges.push(`<span class="brand" title="Kích thước màn hình">${escapeHtml(product.screen_inch)}&quot;</span>`);
    }
    if (product.has_inverter === true) {
        specBadges.push(`<span class="brand" title="Công nghệ tiết kiệm điện Inverter">Inverter</span>`);
    }
    const specBadgesHTML = specBadges.join('');
    const hasPositivePrice = typeof product.price === 'number' && Number.isFinite(product.price) && product.price > 0;
    const priceSuspectHTML = product.price_suspect === true && hasPositivePrice
        ? `<span class="price-suspect-tag" title="Giá thu thập có thể chỉ mang tính tham khảo">Giá tham khảo</span>`
        : '';
    const safeImgSrc = escapeHtml(sanitizeUrl(product.image_url));
    const ratingCount = Number.isFinite(product.rating_count) ? Math.max(0, Math.floor(product.rating_count)) : 0;

    // Top-right badge (score / similarity)
    let scoreBadgeHTML = '';
    if (variant === 'hybrid' && score !== null && score > 0) {
        const scoreParts = [`Điểm hợp nhất: ${score.toFixed(4)}`];
        if (bm25Score !== null) scoreParts.push(`BM25: ${bm25Score.toFixed(2)}`);
        if (knnScore !== null) scoreParts.push(`kNN: ${knnScore.toFixed(3)}`);
        if (rerankScore !== null) scoreParts.push(`Rerank: ${rerankScore.toFixed(3)}`);
        const tooltip = escapeHtml(scoreParts.join(' | '));
        scoreBadgeHTML = `<div class="reco-score hybrid-score" title="${tooltip}">Điểm ${score.toFixed(3)}</div>`;
    } else if (variant === 'semantic' && score !== null) {
        const pct = Math.min(100, Math.max(0, score * 100));
        scoreBadgeHTML = `<div class="reco-score semantic-score" title="Độ tương đồng ngữ nghĩa: ${pct.toFixed(1)}%">${pct.toFixed(0)}%</div>`;
    } else if (score !== null && variant !== 'keyword') {
        const pct = Math.min(100, Math.max(0, score * 100));
        scoreBadgeHTML = `<div class="reco-score" title="Điểm tương đồng: ${pct.toFixed(1)}%">${pct.toFixed(0)}%</div>`;
    }

    // Hybrid rank pills & explanation bar
    let explainHTML = '';
    if (variant === 'hybrid') {
        const pills = [];
        if (bm25Rank !== null) {
            pills.push(`<span class="rank-pill rank-bm25">BM25 #${escapeHtml(bm25Rank)}</span>`);
        }
        if (knnRank !== null) {
            pills.push(`<span class="rank-pill rank-knn">Semantic #${escapeHtml(knnRank)}</span>`);
        }
        if (rerankScore !== null) {
            pills.push(`<span class="rank-pill rank-rerank">Rerank</span>`);
        }
        const explainText = explanation ? `<p class="explain-text" title="${escapeHtml(explanation)}">${escapeHtml(explanation)}</p>` : '';
        if (pills.length > 0 || explainText) {
            explainHTML = `
                <div class="hybrid-explain">
                    ${pills.length > 0 ? `<div class="rank-pills">${pills.join('')}</div>` : ''}
                    ${explainText}
                </div>
            `;
        }
    }

    return `
        <article class="product-card" data-doc-id="${safeDocId}" tabindex="0" title="${safeName}">
            <div class="card-image-container">
                <img src="${safeImgSrc}" alt="${safeName}" loading="lazy" data-product-img="true">
            </div>
            <div class="click-count" title="Lượt quan tâm"><span class="count-num">${ratingCount}</span> <i class="fas fa-eye" aria-hidden="true"></i></div>
            ${scoreBadgeHTML}
            <div class="card-content">
                <h4>${safeName}</h4>
                <div class="card-badges">
                    <span class="category">${safeCategory}</span>
                    ${brandBadgeHTML}
                    ${specBadgesHTML}
                </div>
                ${explainHTML}
                ${createPopularityHTML(ratingCount, true)}
                <div class="card-footer">
                    <div class="price-wrap">
                        <span class="price">${escapeHtml(formatPrice(product.price))}</span>
                        ${priceSuspectHTML}
                    </div>
                    <button type="button" class="btn-detail" aria-label="Xem chi tiết ${safeName}">Chi tiết</button>
                </div>
            </div>
        </article>
    `;
}

function displayProducts(products, gridElement, messageElement, { append = false, variant = 'default', emptyMessage = 'Không tìm thấy sản phẩm phù hợp.' } = {}) {
    if (!append) gridElement.innerHTML = '';
    if (messageElement) messageElement.textContent = '';

    if (!Array.isArray(products) || products.length === 0) {
        if (!append) {
            if (messageElement) {
                messageElement.textContent = emptyMessage;
            } else {
                gridElement.innerHTML = `<p class="message">${escapeHtml(emptyMessage)}</p>`;
            }
        }
        return;
    }

    const cardsHTML = products
        .map((item) => createProductCardHTML(item, variant))
        .join('');

    gridElement.insertAdjacentHTML('beforeend', cardsHTML);
}

// === SECTION VISIBILITY ===
function hideAllResultSections() {
    els.hybridResultsSection.style.display = 'none';
    els.compareResultsSection.style.display = 'none';
    els.categoryResultsSection.style.display = 'none';
    els.allProductsSection.style.display = 'none';
    els.loadMoreProductsBtn.style.display = 'none';
    els.loadMoreCategoryBtn.style.display = 'none';
}

function clearFilterChips() {
    els.activeFiltersBar.innerHTML = '';
    els.activeFiltersBar.style.display = 'none';
}

function renderFilterChips(chips) {
    if (!chips || chips.length === 0) {
        clearFilterChips();
        return;
    }
    const html = chips
        .map((chip) => {
            const safeLabel = escapeHtml(chip.label);
            const safeValue = chip.value !== undefined && chip.value !== null ? escapeHtml(chip.value) : '';
            const safeClass = escapeHtml(chip.type || 'chip-default');
            const iconHtml = chip.icon ? `<i class="fas ${escapeHtml(chip.icon)}" aria-hidden="true"></i>` : '';
            return `<span class="filter-chip ${safeClass}">${iconHtml}<span>${safeLabel}${safeValue ? `: <strong>${safeValue}</strong>` : ''}</span></span>`;
        })
        .join('');
    els.activeFiltersBar.innerHTML = html;
    els.activeFiltersBar.style.display = 'flex';
}

function showPriceValidationError(message) {
    if (!message) {
        els.priceValidationMsg.textContent = '';
        els.priceValidationMsg.style.display = 'none';
        return;
    }
    els.priceValidationMsg.textContent = message;
    els.priceValidationMsg.style.display = 'block';
}

// === HEALTH CHECK ===
async function checkBackendHealth() {
    const indicator = els.healthIndicator;
    const textEl = indicator.querySelector('.status-text');
    try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 6000);
        const response = await fetch(`${API_URL}/health`, { signal: controller.signal });
        clearTimeout(timer);

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        const data = await response.json();
        const isOk = data.status === 'ok' || data.status === 'healthy';
        const esStatus = data.elasticsearch ?? 'unknown';
        const embStatus = data.embedding_model ?? 'unknown';
        const rerankStatus = data.reranker ?? 'disabled';
        const indexName = data.index_name ?? 'N/A';
        const modelName = data.model_name ?? 'N/A';

        indicator.className = `health-indicator ${isOk ? 'status-ok' : 'status-degraded'}`;
        textEl.textContent = isOk ? 'Backend sẵn sàng' : 'Hệ thống suy giảm';
        indicator.title = [
            `Trạng thái: ${data.status ?? 'unknown'}`,
            `Elasticsearch: ${esStatus}`,
            `Embedding: ${embStatus}`,
            `Reranker: ${rerankStatus}`,
            `Index: ${indexName}`,
            `Model: ${modelName}`,
        ].join('\n');
    } catch (error) {
        indicator.className = 'health-indicator status-error';
        textEl.textContent = 'Backend ngoại tuyến';
        indicator.title = `Không thể kết nối ${API_URL}/health (${error.message})`;
    }
}

// === DATA FETCHING ===
async function fetchCategories() {
    try {
        const response = await fetch(`${API_URL}/categories`);
        if (!response.ok) {
            console.warn(`Lỗi ${response.status} khi tải danh mục.`);
            allCategories = [];
        } else {
            const data = await response.json();
            allCategories = Array.isArray(data) ? data.map((c) => String(c)) : [];
        }
        populateCategoryDropdown();
    } catch (error) {
        console.error('Lỗi mạng khi tải categories:', error);
    }
}

function populateCategoryDropdown() {
    const selectedValue = els.categorySelect.value;
    els.categorySelect.innerHTML = '<option value="">-- Tất cả loại --</option>';
    allCategories.forEach((category) => {
        const option = document.createElement('option');
        option.value = category;
        option.textContent = category; // safe textContent
        els.categorySelect.appendChild(option);
    });
    if (allCategories.includes(selectedValue)) {
        els.categorySelect.value = selectedValue;
    }
}

async function fetchBrands(category = '') {
    const reqId = ++brandRequestCounter;
    const previousValue = els.brandSelect.value;
    try {
        const params = new URLSearchParams();
        if (category) params.append('category', category);
        const queryStr = params.toString();
        const url = queryStr ? `${API_URL}/brands?${queryStr}` : `${API_URL}/brands`;
        const response = await fetch(url);
        if (reqId !== brandRequestCounter) return false;
        if (!response.ok) {
            console.warn(`Lỗi ${response.status} khi tải danh sách hãng.`);
            allBrands = [];
        } else {
            const data = await response.json();
            if (reqId !== brandRequestCounter) return false;
            allBrands = Array.isArray(data)
                ? data.map((b) => String(b).trim()).filter((b) => b.length > 0)
                : [];
        }
        populateBrandDropdown(previousValue);
        return true;
    } catch (error) {
        if (reqId !== brandRequestCounter) return false;
        console.error('Lỗi mạng khi tải brands:', error);
        return false;
    }
}

function populateBrandDropdown(preferredValue = '') {
    const selectedValue = preferredValue || els.brandSelect.value;
    els.brandSelect.innerHTML = '<option value="">-- Tất cả hãng --</option>';
    allBrands.forEach((brand) => {
        const option = document.createElement('option');
        option.value = brand;
        option.textContent = brand; // safe textContent
        els.brandSelect.appendChild(option);
    });
    if (selectedValue && allBrands.includes(selectedValue)) {
        els.brandSelect.value = selectedValue;
    } else {
        els.brandSelect.value = '';
    }
}

// === LIVE AUTOCOMPLETE SUGGESTIONS ===
function closeSuggestDropdown() {
    if (!els.suggestDropdown || !els.searchInput) return;
    els.suggestDropdown.hidden = true;
    els.suggestDropdown.innerHTML = '';
    els.searchInput.setAttribute('aria-expanded', 'false');
    els.searchInput.removeAttribute('aria-activedescendant');
    currentSuggestions = [];
    activeSuggestIndex = -1;
}

function updateActiveSuggestItem(nextIndex) {
    const items = els.suggestDropdown.querySelectorAll('.suggest-item');
    if (items.length === 0) {
        activeSuggestIndex = -1;
        els.searchInput.removeAttribute('aria-activedescendant');
        return;
    }

    const total = items.length;
    const normalizedIdx = ((nextIndex % total) + total) % total;
    activeSuggestIndex = normalizedIdx;

    items.forEach((item, idx) => {
        const isActive = idx === normalizedIdx;
        item.classList.toggle('is-active', isActive);
        item.setAttribute('aria-selected', String(isActive));
        if (isActive) {
            els.searchInput.setAttribute('aria-activedescendant', item.id);
            if (typeof item.scrollIntoView === 'function') {
                item.scrollIntoView({ block: 'nearest' });
            }
        }
    });
}

function renderSuggestDropdown(suggestions) {
    currentSuggestions = Array.isArray(suggestions) ? suggestions : [];
    activeSuggestIndex = -1;
    els.searchInput.removeAttribute('aria-activedescendant');

    if (currentSuggestions.length === 0) {
        closeSuggestDropdown();
        return;
    }

    const html = currentSuggestions
        .map((item, idx) => {
            const safeName = escapeHtml(item?.name || '');
            const rawBrand = typeof item?.brand === 'string' ? item.brand.trim() : '';
            const rawCat = typeof item?.category === 'string' ? item.category.trim() : '';
            const metaParts = [];
            if (rawBrand) {
                metaParts.push(`<span class="suggest-meta-brand">${escapeHtml(rawBrand)}</span>`);
            }
            if (rawBrand && rawCat) {
                metaParts.push('<span class="suggest-meta-sep">•</span>');
            }
            if (rawCat) {
                metaParts.push(`<span class="suggest-meta-category">${escapeHtml(rawCat)}</span>`);
            }
            const metaHTML = metaParts.length > 0
                ? `<div class="suggest-item-meta">${metaParts.join('')}</div>`
                : '';
            const priceText = escapeHtml(formatPrice(item?.price));

            return `
                <li
                    id="suggest-option-${idx}"
                    class="suggest-item"
                    role="option"
                    aria-selected="false"
                    data-suggest-index="${idx}"
                >
                    <div class="suggest-item-main">
                        <span class="suggest-item-name">${safeName}</span>
                        ${metaHTML}
                    </div>
                    <span class="suggest-item-price">${priceText}</span>
                </li>
            `;
        })
        .join('');

    els.suggestDropdown.innerHTML = html;
    els.suggestDropdown.hidden = false;
    els.searchInput.setAttribute('aria-expanded', 'true');
}

function selectSuggestion(index) {
    const selected = currentSuggestions[index];
    if (!selected || typeof selected.name !== 'string') {
        closeSuggestDropdown();
        return;
    }
    if (suggestDebounceTimer) {
        clearTimeout(suggestDebounceTimer);
        suggestDebounceTimer = null;
    }
    suggestRequestCounter++;
    els.searchInput.value = selected.name;
    closeSuggestDropdown();
    showPriceValidationError('');
    runCurrentSearchOrBrowse();
}

async function fetchSuggest(queryText) {
    const reqId = ++suggestRequestCounter;
    try {
        const params = new URLSearchParams({
            q: queryText,
            size: String(SUGGEST_SIZE),
        });
        const category = els.categorySelect.value;
        if (category) params.append('category', category);

        const response = await fetch(`${API_URL}/suggest?${params.toString()}`);
        if (reqId !== suggestRequestCounter) return;
        if (!response.ok) {
            closeSuggestDropdown();
            return;
        }
        const data = await response.json();
        if (reqId !== suggestRequestCounter) return;

        // Ensure dropdown does not reopen if input has been cleared or shortened
        if (els.searchInput.value.trim().length < SUGGEST_MIN_LENGTH) {
            closeSuggestDropdown();
            return;
        }
        const suggestions = Array.isArray(data?.suggestions) ? data.suggestions : [];
        renderSuggestDropdown(suggestions);
    } catch {
        if (reqId !== suggestRequestCounter) return;
        closeSuggestDropdown();
    }
}

function scheduleSuggest(rawValue) {
    if (suggestDebounceTimer) {
        clearTimeout(suggestDebounceTimer);
        suggestDebounceTimer = null;
    }
    const trimmed = String(rawValue || '').trim();
    if (trimmed.length < SUGGEST_MIN_LENGTH) {
        suggestRequestCounter++;
        closeSuggestDropdown();
        return;
    }
    suggestDebounceTimer = setTimeout(() => {
        suggestDebounceTimer = null;
        fetchSuggest(trimmed);
    }, SUGGEST_DEBOUNCE_MS);
}

/**
 * Load paginated discovery products (all products).
 */
async function fetchAllProducts(page = 1) {
    if (isLoadingAllProducts) return;
    isLoadingAllProducts = true;

    if (page === 1) {
        hideAllResultSections();
        clearFilterChips();
        els.allProductsSection.style.display = 'block';
        els.productGrid.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tải sản phẩm...</p>';
    } else {
        els.loadMoreProductsBtn.textContent = 'Đang tải...';
        els.loadMoreProductsBtn.disabled = true;
    }

    try {
        const params = new URLSearchParams({
            page: String(page),
            size: String(RESULTS_PER_PAGE),
        });
        const response = await fetch(`${API_URL}/products?${params.toString()}`);
        if (!response.ok) throw await createApiError(response, 'Không tải được sản phẩm');

        const result = await response.json();
        const items = Array.isArray(result.data) ? result.data : [];
        const total = Number.isFinite(result.total) ? result.total : items.length;

        displayProducts(items, els.productGrid, null, {
            append: page > 1,
            variant: 'default',
            emptyMessage: 'Chưa có sản phẩm nào.',
        });

        currentProductPage = page;
        els.loadMoreProductsBtn.style.display = page * RESULTS_PER_PAGE < total ? 'block' : 'none';
    } catch (error) {
        console.error('Lỗi khi tải sản phẩm:', error);
        if (page === 1) {
            els.productGrid.innerHTML = `<p class="message error">${escapeHtml(`Không thể tải sản phẩm: ${error.message}`)}</p>`;
        }
        els.loadMoreProductsBtn.style.display = 'none';
    } finally {
        isLoadingAllProducts = false;
        els.loadMoreProductsBtn.textContent = 'Tải thêm';
        els.loadMoreProductsBtn.disabled = false;
    }
}

/**
 * Load paginated products for a specific category and/or brand.
 */
async function fetchCategoryProducts(category, page = 1, brand = '') {
    if (isLoadingCategory) return;
    isLoadingCategory = true;
    activeCategoryBrowse = category || '';
    activeBrandBrowse = brand || '';

    const headingParts = [];
    if (activeCategoryBrowse) headingParts.push(`Danh mục: ${activeCategoryBrowse}`);
    if (activeBrandBrowse) headingParts.push(`Hãng: ${activeBrandBrowse}`);
    const headingText = headingParts.length > 0 ? headingParts.join(' • ') : 'Sản phẩm theo bộ lọc';

    if (page === 1) {
        hideAllResultSections();
        els.categoryResultsSection.style.display = 'block';
        els.categoryResultsTitle.innerHTML = `<i class="fas fa-folder-open"></i> ${escapeHtml(headingText)}`;
        els.categoryResultsGrid.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tải sản phẩm...</p>';
        els.categoryMessage.textContent = '';

        const chips = [];
        if (activeCategoryBrowse) {
            chips.push({ type: 'chip-category', icon: 'fa-folder-open', label: 'Danh mục', value: activeCategoryBrowse });
        }
        if (activeBrandBrowse) {
            chips.push({ type: 'chip-brand', icon: 'fa-building', label: 'Hãng', value: activeBrandBrowse });
        }
        renderFilterChips(chips);
    } else {
        els.loadMoreCategoryBtn.textContent = 'Đang tải...';
        els.loadMoreCategoryBtn.disabled = true;
    }

    try {
        const params = new URLSearchParams({
            page: String(page),
            size: String(RESULTS_PER_PAGE),
        });
        if (activeCategoryBrowse) params.append('category', activeCategoryBrowse);
        if (activeBrandBrowse) params.append('brand', activeBrandBrowse);

        const response = await fetch(`${API_URL}/products?${params.toString()}`);
        if (!response.ok) throw await createApiError(response, 'Không tải được sản phẩm theo bộ lọc');

        const result = await response.json();
        const items = Array.isArray(result.data) ? result.data : [];
        const total = Number.isFinite(result.total) ? result.total : items.length;

        els.categoryResultsTitle.innerHTML = `<i class="fas fa-folder-open"></i> ${escapeHtml(headingText)} <span class="count-inline">(${escapeHtml(total)} sản phẩm)</span>`;
        displayProducts(items, els.categoryResultsGrid, els.categoryMessage, {
            append: page > 1,
            variant: 'default',
            emptyMessage: 'Không có sản phẩm nào phù hợp với bộ lọc đã chọn.',
        });

        currentCategoryPage = page;
        els.loadMoreCategoryBtn.style.display = page * RESULTS_PER_PAGE < total ? 'block' : 'none';
    } catch (error) {
        console.error('Lỗi khi tải danh mục/hãng:', error);
        els.categoryResultsGrid.innerHTML = '';
        els.categoryMessage.textContent = `❌ ${error.message}`;
        els.categoryMessage.classList.add('error');
        els.loadMoreCategoryBtn.style.display = 'none';
    } finally {
        isLoadingCategory = false;
        els.loadMoreCategoryBtn.textContent = 'Tải thêm';
        els.loadMoreCategoryBtn.disabled = false;
    }
}

/**
 * Append active search filter parameters to URLSearchParams.
 */
function appendPriceParams(params, priceMin, priceMax) {
    if (typeof priceMin === 'number' && Number.isFinite(priceMin)) {
        params.append('price_min', String(Math.round(priceMin)));
    }
    if (typeof priceMax === 'number' && Number.isFinite(priceMax)) {
        params.append('price_max', String(Math.round(priceMax)));
    }
}

/**
 * Perform Hybrid Search (BM25 + kNN).
 */
async function executeHybridSearch(queryText, category, brand, sortBy, priceMin, priceMax, reqId) {
    hideAllResultSections();
    els.hybridResultsSection.style.display = 'block';
    els.hybridResultsGrid.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tìm kiếm hợp nhất (Hybrid)...</p>';
    els.hybridMessage.textContent = '';
    els.hybridMessage.classList.remove('error');
    els.hybridMeta.textContent = '';

    const headingQuery = queryText ? `"${queryText}"` : 'Tất cả sản phẩm theo bộ lọc';
    els.hybridResultsTitle.innerHTML = `<i class="fas fa-layer-group"></i> Kết quả Hybrid cho ${escapeHtml(headingQuery)}`;

    try {
        const effectiveSort = sortBy || 'relevance';
        const params = new URLSearchParams({
            query: queryText,
            size: String(RESULTS_PER_PAGE),
            fusion: DEFAULT_FUSION,
            alpha: DEFAULT_ALPHA,
            rerank: DEFAULT_RERANK,
            sort_by: effectiveSort,
        });
        if (category) params.append('category', category);
        if (brand) params.append('brand', brand);
        appendPriceParams(params, priceMin, priceMax);

        const response = await fetch(`${API_URL}/search-hybrid?${params.toString()}`);
        if (reqId !== searchRequestCounter) return;
        if (!response.ok) throw await createApiError(response, 'Tìm kiếm Hybrid thất bại');

        const data = await response.json();
        if (reqId !== searchRequestCounter) return;

        const results = Array.isArray(data.results) ? data.results : [];
        const total = Number.isFinite(data.total) ? data.total : results.length;
        const latencyMs = typeof data.latency_ms === 'number' && Number.isFinite(data.latency_ms)
            ? data.latency_ms
            : null;
        const parsed = data.parsed_filters && typeof data.parsed_filters === 'object' ? data.parsed_filters : null;
        const activeBrand = brand || (typeof data.brand === 'string' ? data.brand : '');
        const activeSort = typeof data.sort_by === 'string' ? data.sort_by : effectiveSort;

        // Build NLP & filter chips
        const chips = [];
        if (parsed && typeof parsed.clean_query === 'string' && parsed.clean_query.trim()) {
            chips.push({
                type: 'chip-query',
                icon: 'fa-magnifying-glass',
                label: 'Từ khóa sạch',
                value: `"${parsed.clean_query.trim()}"`,
            });
        } else if (queryText) {
            chips.push({
                type: 'chip-query',
                icon: 'fa-magnifying-glass',
                label: 'Từ khóa',
                value: `"${queryText}"`,
            });
        }

        if (parsed && parsed.detected_price_text) {
            chips.push({
                type: 'chip-nlp-price',
                icon: 'fa-wand-magic-sparkles',
                label: 'Tự nhận diện giá',
                value: parsed.detected_price_text,
            });
        }

        if (priceMin !== null || priceMax !== null) {
            chips.push({
                type: 'chip-manual-price',
                icon: 'fa-tag',
                label: 'Lọc giá',
                value: currentPriceFilter.label || formatPriceRangeLabel(priceMin, priceMax),
            });
        } else if (parsed && !parsed.detected_price_text && (parsed.price_min != null || parsed.price_max != null)) {
            chips.push({
                type: 'chip-nlp-price',
                icon: 'fa-tag',
                label: 'Giá nhận diện',
                value: formatPriceRangeLabel(parsed.price_min ?? null, parsed.price_max ?? null),
            });
        }

        if (category) {
            chips.push({
                type: 'chip-category',
                icon: 'fa-folder-open',
                label: 'Danh mục',
                value: category,
            });
        }

        if (activeBrand) {
            chips.push({
                type: 'chip-brand',
                icon: 'fa-building',
                label: 'Hãng',
                value: activeBrand,
            });
        }

        if (activeSort && activeSort !== 'relevance') {
            chips.push({
                type: 'chip-sort',
                icon: 'fa-arrow-down-wide-short',
                label: 'Sắp xếp',
                value: SORT_LABELS[activeSort] || activeSort,
            });
        }

        const fusionLabel = String(data.fusion_method || DEFAULT_FUSION).toUpperCase();
        chips.push({
            type: 'chip-fusion',
            icon: 'fa-layer-group',
            label: data.reranked ? `${fusionLabel} + Rerank` : `Fusion: ${fusionLabel}`,
        });

        if (latencyMs !== null) {
            chips.push({
                type: 'chip-latency',
                icon: 'fa-bolt',
                label: `${latencyMs.toFixed(latencyMs < 10 ? 1 : 0)} ms`,
            });
        }

        renderFilterChips(chips);
        els.hybridMeta.textContent = `${total} kết quả${latencyMs !== null ? ` • ${latencyMs.toFixed(1)} ms` : ''}`;

        displayProducts(results, els.hybridResultsGrid, els.hybridMessage, {
            append: false,
            variant: 'hybrid',
            emptyMessage: 'Không tìm thấy sản phẩm phù hợp với điều kiện tìm kiếm.',
        });
    } catch (error) {
        if (reqId !== searchRequestCounter) return;
        console.error('Lỗi Hybrid search:', error);
        els.hybridResultsGrid.innerHTML = '';
        els.hybridMessage.textContent = `❌ ${error.message}`;
        els.hybridMessage.classList.add('error');
    }
}

/**
 * Perform Compare Mode search: Keyword (BM25) vs Semantic (kNN) side-by-side.
 */
async function executeCompareSearch(queryText, category, brand, priceMin, priceMax, reqId) {
    hideAllResultSections();
    els.compareResultsSection.style.display = 'block';

    const chips = [
        { type: 'chip-fusion', icon: 'fa-columns', label: 'Chế độ: So sánh (BM25 vs kNN)' },
    ];
    if (queryText) {
        chips.push({ type: 'chip-query', icon: 'fa-magnifying-glass', label: 'Truy vấn', value: `"${queryText}"` });
    }
    if (priceMin !== null || priceMax !== null) {
        chips.push({
            type: 'chip-manual-price',
            icon: 'fa-tag',
            label: 'Lọc giá',
            value: currentPriceFilter.label || formatPriceRangeLabel(priceMin, priceMax),
        });
    }
    if (category) {
        chips.push({ type: 'chip-category', icon: 'fa-folder-open', label: 'Danh mục', value: category });
    }
    if (brand) {
        chips.push({ type: 'chip-brand', icon: 'fa-building', label: 'Hãng', value: brand });
    }
    renderFilterChips(chips);

    els.keywordResultsTitle.innerHTML = `<i class="fas fa-key"></i> Từ khóa (BM25)`;
    els.semanticTitle.innerHTML = `<i class="fas fa-brain"></i> Ngữ nghĩa (kNN Semantic)`;

    els.keywordResultsGrid.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tìm theo từ khóa...</p>';
    els.semanticSuggestionsGrid.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tìm gợi ý ngữ nghĩa...</p>';
    els.keywordMessage.textContent = '';
    els.semanticMessage.textContent = '';
    els.keywordMessage.classList.remove('error');
    els.semanticMessage.classList.remove('error');

    const keywordPromise = (async () => {
        try {
            const params = new URLSearchParams({
                query: queryText,
                size: String(RESULTS_PER_PAGE),
            });
            if (category) params.append('category', category);
            if (brand) params.append('brand', brand);
            appendPriceParams(params, priceMin, priceMax);

            const response = await fetch(`${API_URL}/search-keyword?${params.toString()}`);
            if (reqId !== searchRequestCounter) return;
            if (!response.ok) throw await createApiError(response, 'Tìm kiếm từ khóa thất bại');

            const results = await response.json();
            if (reqId !== searchRequestCounter) return;
            const list = Array.isArray(results) ? results : [];
            els.keywordResultsTitle.innerHTML = `<i class="fas fa-key"></i> Từ khóa (BM25) <span class="count-inline">(${escapeHtml(list.length)})</span>`;
            displayProducts(list, els.keywordResultsGrid, els.keywordMessage, {
                variant: 'keyword',
                emptyMessage: 'Không có kết quả khớp từ khóa.',
            });
        } catch (error) {
            if (reqId !== searchRequestCounter) return;
            console.error('Lỗi khi tìm kiếm keyword:', error);
            els.keywordResultsGrid.innerHTML = '';
            els.keywordMessage.textContent = `❌ ${error.message}`;
            els.keywordMessage.classList.add('error');
        }
    })();

    const semanticPromise = (async () => {
        try {
            const params = new URLSearchParams({ query: queryText });
            if (category) params.append('category', category);
            if (brand) params.append('brand', brand);
            appendPriceParams(params, priceMin, priceMax);

            const response = await fetch(`${API_URL}/search-semantic-suggestions?${params.toString()}`);
            if (reqId !== searchRequestCounter) return;
            if (!response.ok) throw await createApiError(response, 'Tìm kiếm ngữ nghĩa thất bại');

            const suggestions = await response.json();
            if (reqId !== searchRequestCounter) return;
            const list = Array.isArray(suggestions) ? suggestions : [];
            els.semanticTitle.innerHTML = `<i class="fas fa-brain"></i> Ngữ nghĩa (kNN Semantic) <span class="count-inline">(${escapeHtml(list.length)})</span>`;
            displayProducts(list, els.semanticSuggestionsGrid, els.semanticMessage, {
                variant: 'semantic',
                emptyMessage: 'Không có gợi ý ngữ nghĩa.',
            });
        } catch (error) {
            if (reqId !== searchRequestCounter) return;
            console.error('Lỗi khi lấy gợi ý semantic:', error);
            els.semanticSuggestionsGrid.innerHTML = '';
            els.semanticMessage.textContent = `❌ ${error.message}`;
            els.semanticMessage.classList.add('error');
        }
    })();

    await Promise.allSettled([keywordPromise, semanticPromise]);
}

/**
 * Determine whether a search, category browse, or discovery list should run.
 */
function hasActivePriceFilter() {
    return currentPriceFilter.min !== null || currentPriceFilter.max !== null;
}

function runCurrentSearchOrBrowse() {
    const query = els.searchInput.value.trim();
    const category = els.categorySelect.value;
    const brand = els.brandSelect.value;
    const sortBy = els.sortSelect ? els.sortSelect.value || 'relevance' : 'relevance';
    const priceActive = hasActivePriceFilter();
    const reqId = ++searchRequestCounter;

    if (currentSearchMode === 'hybrid' && (query || priceActive || sortBy !== 'relevance')) {
        executeHybridSearch(query, category, brand, sortBy, currentPriceFilter.min, currentPriceFilter.max, reqId);
    } else if (currentSearchMode === 'compare' && (query || priceActive)) {
        executeCompareSearch(query, category, brand, currentPriceFilter.min, currentPriceFilter.max, reqId);
    } else if (category || brand) {
        currentCategoryPage = 1;
        fetchCategoryProducts(category, 1, brand);
    } else {
        currentProductPage = 1;
        fetchAllProducts(1);
    }
}

function syncSortControlState() {
    const isHybrid = currentSearchMode === 'hybrid';
    if (!els.sortSelect || !els.sortControl || !els.sortHint) return;
    els.sortSelect.disabled = !isHybrid;
    els.sortControl.classList.toggle('is-disabled', !isHybrid);
    els.sortHint.hidden = isHybrid;
    els.sortControl.title = isHybrid
        ? 'Sắp xếp kết quả tìm kiếm Hybrid'
        : 'Chức năng sắp xếp chỉ áp dụng ở chế độ Tìm kiếm Hợp nhất (Hybrid)';
}

// === MODAL DETAILS & RECOMMENDATIONS ===
async function fetchProductDetailsAndRecommendations(docId) {
    const reqId = ++modalRequestCounter;
    els.modalContent.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tải chi tiết...</p>';
    els.modalRecoList.innerHTML = '<p class="message"><i class="fas fa-spinner fa-spin"></i> Đang tải gợi ý...</p>';
    els.modalTitle.textContent = 'Đang tải...';

    if (typeof MicroModal !== 'undefined') {
        MicroModal.show('product-modal', {
            onShow: (modal) => {
                const container = modal.querySelector('.modal-container');
                if (container) container.scrollTop = 0;
            },
        });
    }

    try {
        const params = new URLSearchParams({ k: '5', diversify: 'true' });
        const response = await fetch(`${API_URL}/recommend/${encodeURIComponent(docId)}?${params.toString()}`);
        if (reqId !== modalRequestCounter) return;
        if (!response.ok) throw await createApiError(response, 'Lỗi tải chi tiết/gợi ý');

        const data = await response.json();
        if (reqId !== modalRequestCounter) return;

        const product = data.original_product;
        const recommendations = Array.isArray(data.recommendations) ? data.recommendations : [];
        if (!product) throw new Error('Không có dữ liệu sản phẩm gốc.');

        const safeName = escapeHtml(product.name || 'Chi tiết sản phẩm');
        const safeCategory = escapeHtml(product.category || 'Khác');
        const rawBrand = typeof product.brand === 'string' ? product.brand.trim() : '';
        const modalBrandHTML = rawBrand
            ? `<span class="modal-brand-badge"><i class="fas fa-building" aria-hidden="true"></i> ${escapeHtml(rawBrand)}</span>`
            : '';
        const hasPositivePrice = typeof product.price === 'number' && Number.isFinite(product.price) && product.price > 0;
        const modalPriceSuspectHTML = product.price_suspect === true && hasPositivePrice
            ? `<span class="price-suspect-tag" title="Giá thu thập có thể chỉ mang tính tham khảo">Giá tham khảo</span>`
            : '';
        const safeImg = escapeHtml(sanitizeUrl(product.image_url));
        const ratingCount = Number.isFinite(product.rating_count) ? Math.max(0, Math.floor(product.rating_count)) : 0;
        const formattedDesc = formatDescription(product.description);

        els.modalTitle.textContent = product.name || 'Chi tiết sản phẩm';
        els.modalContent.innerHTML = `
            <div class="modal-img-wrap">
                <img src="${safeImg}" alt="${safeName}" data-product-img="true">
            </div>
            <h3>${safeName}</h3>
            <div class="modal-meta-row">
                <span class="modal-category-badge"><i class="fas fa-tag" aria-hidden="true"></i> ${safeCategory}</span>
                ${modalBrandHTML}
                ${createPopularityHTML(ratingCount, false)}
            </div>
            <div class="modal-price-wrap">
                <div class="price">${escapeHtml(formatPrice(product.price))}</div>
                ${modalPriceSuspectHTML}
            </div>
            <h4>Mô tả sản phẩm</h4>
            <p class="description">${formattedDesc}</p>
        `;

        if (recommendations.length > 0) {
            const recoHTML = recommendations
                .map((item) => {
                    const normalized = normalizeProductItem(item);
                    if (!normalized) return '';
                    const { docId: recoId, product: recoProduct, score, explanation } = normalized;
                    const recoName = escapeHtml(recoProduct.name || 'Sản phẩm');
                    const recoImg = escapeHtml(sanitizeUrl(recoProduct.image_url));
                    const recoPrice = escapeHtml(formatPrice(recoProduct.price));
                    const recoClicks = Number.isFinite(recoProduct.rating_count)
                        ? Math.max(0, Math.floor(recoProduct.rating_count))
                        : 0;
                    const scorePct = score !== null ? Math.min(100, Math.max(0, score * 100)) : null;
                    const explainBadge = explanation
                        ? `<span class="reco-explain-pill" title="${escapeHtml(explanation)}">${escapeHtml(explanation)}</span>`
                        : '';
                    const scorePill = scorePct !== null
                        ? `<span class="reco-modal-score" title="Độ tương đồng: ${scorePct.toFixed(1)}%">${scorePct.toFixed(0)}%</span>`
                        : '';

                    return `
                        <div class="reco-card-modal" data-doc-id="${escapeHtml(recoId)}" tabindex="0" role="button" title="${recoName}">
                            <img src="${recoImg}" alt="${recoName}" loading="lazy" data-product-img="true">
                            <div class="reco-card-modal-info">
                                <p class="reco-card-title">${recoName}</p>
                                <div class="reco-card-price">${recoPrice}</div>
                                ${explainBadge}
                                <div class="reco-card-meta">
                                    <span class="reco-card-views"><i class="fas fa-eye" aria-hidden="true"></i> ${recoClicks} lượt</span>
                                    ${scorePill}
                                </div>
                            </div>
                        </div>
                    `;
                })
                .join('');
            els.modalRecoList.innerHTML = recoHTML || '<p class="message">Không có gợi ý.</p>';
        } else {
            els.modalRecoList.innerHTML = '<p class="message">Không có sản phẩm tương tự.</p>';
        }
    } catch (error) {
        if (reqId !== modalRequestCounter) return;
        console.error('Lỗi fetch chi tiết/gợi ý:', error);
        els.modalTitle.textContent = 'Lỗi';
        els.modalContent.innerHTML = `<p class="message error">${escapeHtml(`❌ ${error.message}`)}</p>`;
        els.modalRecoList.innerHTML = '<p class="message error">❌ Lỗi tải gợi ý.</p>';
    }
}

// === CLICK LOGGING (WITH DEDUPLICATION) ===
function incrementVisibleClickCounts(docId) {
    const selector = `.product-card[data-doc-id="${escapeSelectorValue(docId)}"]`;
    document.querySelectorAll(selector).forEach((card) => {
        card.querySelectorAll('.count-num').forEach((el) => {
            const current = parseInt(el.textContent, 10) || 0;
            el.textContent = String(current + 1);
        });
        const popCount = card.querySelector('.popularity-count');
        if (popCount && !popCount.querySelector('.count-num')) {
            const match = popCount.textContent.match(/\d+/);
            const current = match ? parseInt(match[0], 10) : 0;
            popCount.textContent = `${current + 1} lượt quan tâm`;
        }
    });
}

function logProductClick(docId) {
    if (!docId) return;
    fetch(`${API_URL}/log-click`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            product_id: docId,
            client_id: getClientId(),
        }),
    })
        .then(async (response) => {
            if (!response.ok) return;
            const data = await response.json();
            if (data && data.status === 'logged') {
                incrementVisibleClickCounts(docId);
            }
        })
        .catch((error) => {
            console.warn('Không thể ghi nhận lượt click:', error);
        });
}

// === EVENT DELEGATION ===
function bindProductGridListeners(gridElement) {
    if (!gridElement || gridElement.dataset.listenerAttached === 'true') return;
    gridElement.dataset.listenerAttached = 'true';

    const openCard = (card) => {
        const docId = card.dataset.docId;
        if (!docId) return;
        logProductClick(docId);
        fetchProductDetailsAndRecommendations(docId);
    };

    gridElement.addEventListener('click', (event) => {
        const card = event.target.closest('.product-card');
        if (!card || card.classList.contains('error-card')) return;
        openCard(card);
    });

    gridElement.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            const card = event.target.closest('.product-card');
            if (!card || card.classList.contains('error-card')) return;
            event.preventDefault();
            openCard(card);
        }
    });
}

function bindModalRecoListeners(listElement) {
    if (!listElement || listElement.dataset.recoListenerBound === 'true') return;
    listElement.dataset.recoListenerBound = 'true';

    const openReco = (card) => {
        const docId = card.dataset.docId;
        if (!docId) return;
        logProductClick(docId);
        fetchProductDetailsAndRecommendations(docId);
    };

    listElement.addEventListener('click', (event) => {
        const card = event.target.closest('.reco-card-modal');
        if (!card) return;
        openReco(card);
    });

    listElement.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            const card = event.target.closest('.reco-card-modal');
            if (!card) return;
            event.preventDefault();
            openReco(card);
        }
    });
}

// === PRICE FILTER CONTROLS ===
function setActivePricePresetButton(presetKey) {
    document.querySelectorAll('.price-btn[data-price-range]').forEach((btn) => {
        const key = btn.getAttribute('data-price-range') || '';
        btn.classList.toggle('active', key === presetKey);
    });
}

function resetPriceFilterState({ clearInputs = true } = {}) {
    currentPriceFilter = { min: null, max: null, label: null, presetKey: '' };
    setActivePricePresetButton('');
    if (clearInputs) {
        els.priceMinInput.value = '';
        els.priceMaxInput.value = '';
    }
    showPriceValidationError('');
}

// === INITIALIZATION ===
document.addEventListener('DOMContentLoaded', () => {
    els = {
        appContent: document.getElementById('app-content'),
        docContent: document.getElementById('doc-content'),
        navTabApp: document.getElementById('nav-tab-app'),
        navTabDoc: document.getElementById('nav-tab-doc'),
        healthIndicator: document.getElementById('health-indicator'),
        homeLink: document.getElementById('home-link-app'),
        searchForm: document.getElementById('search-form'),
        searchInputWrap: document.querySelector('.search-input-wrap'),
        searchInput: document.getElementById('search-input'),
        suggestDropdown: document.getElementById('suggest-dropdown'),
        categorySelect: document.getElementById('category-select'),
        brandSelect: document.getElementById('brand-select'),
        sortControl: document.getElementById('sort-control'),
        sortSelect: document.getElementById('sort-select'),
        sortHint: document.getElementById('sort-hint'),
        priceMinInput: document.getElementById('price-min-input'),
        priceMaxInput: document.getElementById('price-max-input'),
        applyCustomPriceBtn: document.getElementById('apply-custom-price'),
        clearPriceFilterBtn: document.getElementById('clear-price-filter'),
        priceValidationMsg: document.getElementById('price-validation-msg'),
        modeBtnHybrid: document.getElementById('mode-btn-hybrid'),
        modeBtnCompare: document.getElementById('mode-btn-compare'),
        activeFiltersBar: document.getElementById('active-filters-bar'),
        hybridResultsSection: document.getElementById('hybrid-results-section'),
        hybridResultsTitle: document.getElementById('hybrid-results-title'),
        hybridMeta: document.getElementById('hybrid-meta'),
        hybridResultsGrid: document.getElementById('hybrid-results-grid'),
        hybridMessage: document.getElementById('hybrid-message'),
        compareResultsSection: document.getElementById('compare-results-section'),
        keywordResultsTitle: document.getElementById('keyword-results-title'),
        keywordResultsGrid: document.getElementById('keyword-results-grid'),
        keywordMessage: document.getElementById('keyword-message'),
        semanticTitle: document.getElementById('semantic-title'),
        semanticSuggestionsGrid: document.getElementById('semantic-suggestions-grid'),
        semanticMessage: document.getElementById('semantic-message'),
        categoryResultsSection: document.getElementById('category-results-section'),
        categoryResultsTitle: document.getElementById('category-results-title'),
        categoryResultsGrid: document.getElementById('category-results-grid'),
        categoryMessage: document.getElementById('category-message'),
        loadMoreCategoryBtn: document.getElementById('load-more-category'),
        allProductsSection: document.getElementById('all-products-section'),
        productGrid: document.getElementById('product-grid'),
        loadMoreProductsBtn: document.getElementById('load-more-products'),
        modalTitle: document.getElementById('modal-title'),
        modalContent: document.querySelector('#modal-content-main .modal-product-details'),
        modalRecoList: document.getElementById('modal-recommendation-list'),
    };

    // Safe capturing image fallback listener (no inline JS handlers)
    document.addEventListener(
        'error',
        (event) => {
            const target = event.target;
            if (
                target &&
                target.tagName === 'IMG' &&
                target.hasAttribute('data-product-img') &&
                target.dataset.fallbackApplied !== 'true'
            ) {
                target.dataset.fallbackApplied = 'true';
                target.src = PLACEHOLDER_IMAGE;
            }
        },
        true
    );

    // Initialize MicroModal
    if (typeof MicroModal !== 'undefined') {
        try {
            MicroModal.init({
                closeTrigger: 'data-micromodal-close',
                disableScroll: true,
                disableFocus: false,
                awaitOpenAnimation: false,
                awaitCloseAnimation: true,
                debugMode: false,
            });
        } catch (error) {
            console.error('MicroModal init error:', error);
        }
    }

    // Navigation tabs
    els.navTabApp.addEventListener('click', () => {
        els.navTabApp.classList.add('active');
        els.navTabDoc.classList.remove('active');
        els.appContent.classList.add('active');
        els.docContent.classList.remove('active');
    });
    els.navTabDoc.addEventListener('click', () => {
        els.navTabDoc.classList.add('active');
        els.navTabApp.classList.remove('active');
        els.docContent.classList.add('active');
        els.appContent.classList.remove('active');
    });

    // Home link resets all filters and reloads discovery list
    els.homeLink.addEventListener('click', (e) => {
        e.preventDefault();
        if (suggestDebounceTimer) {
            clearTimeout(suggestDebounceTimer);
            suggestDebounceTimer = null;
        }
        suggestRequestCounter++;
        closeSuggestDropdown();
        els.searchInput.value = '';
        els.categorySelect.value = '';
        els.brandSelect.value = '';
        els.sortSelect.value = 'relevance';
        activeCategoryBrowse = '';
        activeBrandBrowse = '';
        resetPriceFilterState();
        searchRequestCounter++;
        fetchBrands('');
        fetchAllProducts(1);
    });

    // Search form submit
    els.searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        if (suggestDebounceTimer) {
            clearTimeout(suggestDebounceTimer);
            suggestDebounceTimer = null;
        }
        suggestRequestCounter++;
        closeSuggestDropdown();
        showPriceValidationError('');
        runCurrentSearchOrBrowse();
    });

    // Mode switcher
    const switchMode = (newMode) => {
        if (currentSearchMode === newMode) return;
        currentSearchMode = newMode;
        const isHybrid = newMode === 'hybrid';
        els.modeBtnHybrid.classList.toggle('active', isHybrid);
        els.modeBtnHybrid.setAttribute('aria-pressed', String(isHybrid));
        els.modeBtnCompare.classList.toggle('active', !isHybrid);
        els.modeBtnCompare.setAttribute('aria-pressed', String(!isHybrid));
        syncSortControlState();

        if (els.searchInput.value.trim() || hasActivePriceFilter() || els.sortSelect.value !== 'relevance') {
            runCurrentSearchOrBrowse();
        }
    };
    els.modeBtnHybrid.addEventListener('click', () => switchMode('hybrid'));
    els.modeBtnCompare.addEventListener('click', () => switchMode('compare'));

    // Sort selector (Hybrid mode)
    els.sortSelect.addEventListener('change', () => {
        if (currentSearchMode === 'hybrid') {
            runCurrentSearchOrBrowse();
        }
    });

    // Quick price preset buttons
    document.querySelectorAll('.price-btn[data-price-range]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const key = btn.getAttribute('data-price-range') || '';
            const preset = PRICE_PRESETS[key] || PRICE_PRESETS[''];
            currentPriceFilter = {
                min: preset.min,
                max: preset.max,
                label: preset.label,
                presetKey: key,
            };
            setActivePricePresetButton(key);
            els.priceMinInput.value = preset.min !== null ? String(preset.min / 1_000_000) : '';
            els.priceMaxInput.value = preset.max !== null ? String(preset.max / 1_000_000) : '';
            showPriceValidationError('');
            runCurrentSearchOrBrowse();
        });
    });

    // Custom price min/max apply button
    const applyCustomPrice = () => {
        const rawMin = els.priceMinInput.value.trim();
        const rawMax = els.priceMaxInput.value.trim();
        const minM = rawMin === '' ? null : Number(rawMin);
        const maxM = rawMax === '' ? null : Number(rawMax);

        if ((minM !== null && (!Number.isFinite(minM) || minM < 0)) ||
            (maxM !== null && (!Number.isFinite(maxM) || maxM < 0))) {
            showPriceValidationError('Vui lòng nhập khoảng giá hợp lệ (số không âm, đơn vị triệu đồng).');
            return;
        }
        if (minM !== null && maxM !== null && minM > maxM) {
            showPriceValidationError('Giá tối thiểu không được lớn hơn giá tối đa.');
            return;
        }

        showPriceValidationError('');
        const minVnd = minM !== null ? Math.round(minM * 1_000_000) : null;
        const maxVnd = maxM !== null ? Math.round(maxM * 1_000_000) : null;

        currentPriceFilter = {
            min: minVnd,
            max: maxVnd,
            label: minVnd === null && maxVnd === null ? null : formatPriceRangeLabel(minVnd, maxVnd),
            presetKey: minVnd === null && maxVnd === null ? '' : '__custom__',
        };
        setActivePricePresetButton(currentPriceFilter.presetKey);
        runCurrentSearchOrBrowse();
    };
    els.applyCustomPriceBtn.addEventListener('click', applyCustomPrice);
    [els.priceMinInput, els.priceMaxInput].forEach((input) => {
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                applyCustomPrice();
            }
        });
    });

    // Clear price filter button
    els.clearPriceFilterBtn.addEventListener('click', () => {
        resetPriceFilterState();
        runCurrentSearchOrBrowse();
    });

    // Category dropdown change: refresh brand facets (preserving if still valid), then search/browse
    els.categorySelect.addEventListener('change', async () => {
        const category = els.categorySelect.value;
        closeSuggestDropdown();
        const myBrandReq = brandRequestCounter + 1;
        await fetchBrands(category);
        if (brandRequestCounter !== myBrandReq) return;
        runCurrentSearchOrBrowse();
    });

    // Brand dropdown change
    els.brandSelect.addEventListener('change', () => {
        runCurrentSearchOrBrowse();
    });

    // Live autocomplete input + reset to discovery/browse when everything is empty
    els.searchInput.addEventListener('input', () => {
        const raw = els.searchInput.value;
        scheduleSuggest(raw);
        if (raw.trim() === '' && !hasActivePriceFilter() && (currentSearchMode !== 'hybrid' || els.sortSelect.value === 'relevance')) {
            const category = els.categorySelect.value;
            const brand = els.brandSelect.value;
            if (category || brand) {
                fetchCategoryProducts(category, 1, brand);
            } else {
                searchRequestCounter++;
                fetchAllProducts(1);
            }
        }
    });

    // Autocomplete keyboard navigation
    els.searchInput.addEventListener('keydown', (e) => {
        const isDropdownOpen = !els.suggestDropdown.hidden && currentSuggestions.length > 0;
        if (e.key === 'ArrowDown') {
            if (!isDropdownOpen) return;
            e.preventDefault();
            updateActiveSuggestItem(activeSuggestIndex + 1);
        } else if (e.key === 'ArrowUp') {
            if (!isDropdownOpen) return;
            e.preventDefault();
            updateActiveSuggestItem(activeSuggestIndex <= 0 ? currentSuggestions.length - 1 : activeSuggestIndex - 1);
        } else if (e.key === 'Enter') {
            if (isDropdownOpen && activeSuggestIndex >= 0) {
                e.preventDefault();
                selectSuggestion(activeSuggestIndex);
            } else {
                closeSuggestDropdown();
            }
        } else if (e.key === 'Escape') {
            if (!els.suggestDropdown.hidden) {
                e.preventDefault();
                closeSuggestDropdown();
            }
        }
    });

    // Autocomplete pointer selection (mousedown prevents blur/outside races)
    els.suggestDropdown.addEventListener('mousedown', (e) => {
        const item = e.target.closest('.suggest-item');
        if (!item) return;
        e.preventDefault();
        const idx = parseInt(item.getAttribute('data-suggest-index'), 10);
        if (Number.isInteger(idx) && idx >= 0) {
            selectSuggestion(idx);
        }
    });

    // Close autocomplete dropdown when clicking outside .search-input-wrap
    document.addEventListener('click', (e) => {
        if (els.searchInputWrap && !els.searchInputWrap.contains(e.target)) {
            closeSuggestDropdown();
        }
    });

    // Pagination buttons
    els.loadMoreProductsBtn.addEventListener('click', () => {
        if (!isLoadingAllProducts) {
            fetchAllProducts(currentProductPage + 1);
        }
    });
    els.loadMoreCategoryBtn.addEventListener('click', () => {
        if (!isLoadingCategory && (activeCategoryBrowse || activeBrandBrowse)) {
            fetchCategoryProducts(activeCategoryBrowse, currentCategoryPage + 1, activeBrandBrowse);
        }
    });

    // Attach delegated event listeners once
    bindProductGridListeners(els.productGrid);
    bindProductGridListeners(els.hybridResultsGrid);
    bindProductGridListeners(els.keywordResultsGrid);
    bindProductGridListeners(els.semanticSuggestionsGrid);
    bindProductGridListeners(els.categoryResultsGrid);
    bindModalRecoListeners(els.modalRecoList);

    // Sync sort control initial state
    syncSortControlState();

    // Ensure client_id is initialized early
    getClientId();

    // Non-blocking startup fetches
    checkBackendHealth();
    fetchCategories();
    fetchBrands('');
    fetchAllProducts(1);
});
