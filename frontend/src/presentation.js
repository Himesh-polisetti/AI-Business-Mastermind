// Presentation only: canonical answers and full evidence metadata remain unchanged.
export function safeWebUrl(value) {
    try {
        const url = new URL(String(value || ''));
        return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password ? url.href : '';
    } catch { return ''; }
}

export function friendlyNotice(value) {
    return String(value || '')
        .replace(/\b(?:Cloudflare(?: Workers AI)?|Groq|Ollama|GPT-OSS(?: 20B)?|qwen[\w.:/-]*)\b/gi, 'AI service')
        .replace(/\bTavily\b/gi, 'web search')
        .replace(/\b(?:Pinecone(?: dense)?|BM25(?:_fts5)?|agentic[_ ]hybrid[_ ]graph|graph_rag)\b/gi, 'knowledge base')
        .replace(/\bSemantic verification unavailable\b/gi, 'Content verification could not be completed')
        .replace(/\bOutput limit reached\b/gi, 'The response reached its length limit')
        .replace(/\bReport generation unavailable; retained completed evidence and calculations\b/gi, 'The analysis could not be completed; available results have been retained')
        .replace(/\b(?:OllamaError|CloudflareError|GroqError|RuntimeError|ProviderError|BudgetExceeded)\b/g, 'service error')
        .replace(/\b(market|strategy|finance|opportunity|document)\s*\(t\d+\):\s*(?:service error|\w+Error)/gi,
            (_, agent) => agentLabel(agent.toLowerCase()) + ' could not be completed')
        .replace(/\bN\d+(?:;\s*N\d+)*\b;?\s*/g, '')
        .trim();
}

const STATUS_LABELS = {
    start: 'Understanding your question',
    supervisor: 'Planning your answer',
    moderate_plan: 'Preparing specialist agents',
    planner: 'Planning the analysis',
    execute: 'Preparing your answer',
    synthesis: 'Preparing your answer',
    unified_synthesis: 'Preparing your answer',
    section_synthesis: 'Preparing your answer',
    claim_synthesis: 'Preparing your answer',
    unified_coverage: 'Completing the remaining details',
    relevance_check: 'Checking your answer',
    bounded_correction: 'Refining your answer',
    critic: 'Reviewing the analysis',
    quick_answer: 'Preparing your answer'
};

export function publicStatus(data = {}) {
    const status = String(data.status || '');
    // Node IDs are internal. Only known semantic stages or safe generic labels appear.
    if (/^running|^using/i.test(status)) return 'Using specialist agents';
    if (data.node && STATUS_LABELS[data.node]) return STATUS_LABELS[data.node];
    if (/^summarizing|^reading/i.test(status)) return 'Reading your documents';
    if (/^completing/i.test(status)) return 'Completing the remaining details';
    if (/^check|^review|^validat/i.test(status)) return 'Checking your answer';
    if (/^refin/i.test(status)) return 'Refining your answer';
    if (/^prepar|^synthesiz|^generat/i.test(status)) return 'Preparing your answer';
    if (/^planning|^choosing/i.test(status)) return 'Planning your answer';
    if (/^understand|^analyz/i.test(status)) return 'Understanding your question';
    return 'Working on your request';
}

export function retrievalLabel(type) {
    return type === 'web' ? 'Web search' : type === 'document' ? 'Document analysis' : 'Knowledge base';
}

export function agentLabel(agent) {
    return ({market: 'Market research', strategy: 'Business strategy',
        finance: 'Financial analysis', opportunity: 'Opportunity analysis',
        document: 'Document analysis'})[agent] || 'Specialist analysis';
}

export function workStatus(status) {
    return status === 'completed' ? 'Complete' : status === 'failed' ? 'Unavailable' :
        status === 'queued' ? 'Waiting' : 'In progress';
}

function refHeading(line) {
    return /^(?:#{1,6}\s+)?\*{0,2}(?:Evidence references|Evidence References)\*{0,2}\s*:?\s*$/i.test(line.trim());
}
const refLine = /^\s*[-*]\s*\[(E\d+)\]\s*:?\s*(.*)$/i;
const fallbackHeading = /^\s*#{1,6}\s+(?:Retrieved evidence \(not a completed analysis\)|Available evidence and calculations)\s*$/i;
const excerptLine = /^\s*[-*]\s*Excerpt\s+\[(?:E\d+)\]\\?:/i;

// Extract only generated evidence footers and explicitly marked fallback excerpts.
// Do not edit code blocks, financial tables, or ordinary quoted text.
export function prepareAnswer(content, metadata = {}, { streaming = false } = {}) {
    const text = typeof content === 'string' ? content : content == null ? '' : JSON.stringify(content, null, 2);
    const sources = Array.isArray(metadata?.sources) ? metadata.sources : [];
    const web = [];
    const seen = new Set();
    let knowledgeCount = 0, documentCount = 0;
    for (const src of sources) {
        if (!src || typeof src !== 'object') continue;
        const url = safeWebUrl(src.url);
        if (url) {
            if (!seen.has(url)) {
                seen.add(url);
                web.push({url, title: String(src.title || new URL(url).hostname), date: src.published_date || ''});
            }
        } else if (src.type === 'document' || src.agent === 'document') documentCount++;
        else if (src.type !== 'finance' && src.agent !== 'finance' && (src.source || src.type)) knowledgeCount++;
    }
    const refs = new Map();
    // Explicit index is returned by the new backend. Legacy answers use footers.
    for (const [id, raw] of Object.entries(metadata?.web_citations || {})) {
        const url = safeWebUrl(raw);
        if (/^E\d+$/i.test(id) && url && seen.has(url)) refs.set(id.toUpperCase(), url);
    }
    const lines = text.replace(/\r\n/g, '\n').split('\n');
    const kept = [];
    let fence = null, footer = false, hiddenEvidence = false, excerptBlock = false;
    
    for (const [lineNumber, line] of lines.entries()) {
        const matchFence = line.match(/^\s*(`{3,}|~{3,})/);
        if (matchFence) {
            const marker = matchFence[1][0];
            if (!fence) fence = marker;
            else if (fence === marker) fence = null;
            footer = false; excerptBlock = false;
            kept.push(line); continue;
        }
        if (fence) { kept.push(line); continue; }
        if (refHeading(line)) { footer = true; continue; }
        if (footer) {
            const match = line.match(refLine);
            if (match) {
                const raw = match[2].match(/https?:\/\/[^\s<>\])]+/i)?.[0];
                const url = safeWebUrl(raw);
                // Use only URLs already returned as source metadata, not invented links.
                if (url && seen.has(url)) refs.set(match[1].toUpperCase(), url);
                continue;
            }
            if (!line.trim()) continue;
            // During streaming, the current final line may be an unfinished reference.
            if (streaming && lineNumber === lines.length - 1 && /^\s*[-*]\s*\[E?\d*\]?/i.test(line)) continue;
            footer = false;
        }
        if (fallbackHeading.test(line)) {
            hiddenEvidence = true; excerptBlock = true; continue;
        }
        if (excerptLine.test(line)) {
            hiddenEvidence = true; excerptBlock = true; continue;
        }
        if (excerptBlock && /^\s{2,}\S/.test(line)) continue;
        if (excerptBlock && !line.trim()) continue;
        excerptBlock = false;
        kept.push(line);
    }
    const used = new Set();
    const citationPattern = /[ \t]*\[((?:E\d+)(?:\s*,\s*E\d+)*)\](?!\()/gi;
    let currentFence = null;
    let body = kept.map(line => {
        const fm = line.match(/^\s*(`{3,}|~{3,})/);
        if (fm) { const m=fm[1][0]; currentFence=currentFence===m?null:currentFence||m; return line; }
        if (currentFence) return line;
        if (/^\*\*Limitations:\*\*/i.test(line)) {
            return '**Limitations:** ' + friendlyNotice(line.replace(/^\*\*Limitations:\*\*\s*/i, ''));
        }
        // Leave inline code literal.
        return line.split(/(`+[^`]*`+)/g).map((part, index) => index % 2 ? part :
            part.replace(citationPattern, (_, ids) => ids.split(',').map(id => {
                const url = refs.get(id.trim().toUpperCase());
                if (!url || streaming) return '';
                used.add(url);
                const number = web.findIndex(s => s.url === url) + 1;
                return number > 0 ? ` [${number}](<${url}>)` : '';
            }).join(''))
        ).join('');
    }).join('\n').trim();
    if (streaming) body = body.replace(/(?:\n|^)\*{0,2}Evidence refer(?:e(?:n(?:c(?:e(?:s)?)?)?)?)?\*{0,2}$/i, '').replace(/\s*\[E\d*$/, '').trim();
    if (hiddenEvidence) {
        const explanation = 'I retrieved supporting material, but could not complete a reliable explanation. Please try again or narrow the question.';
        body = (explanation + (body ? '\n\n' + body : ''));
    }
    // Only separate the explicit terminal limitations block; preserve all substantive
    // missing-input notes and any qualifications within the answer.
    let limitation = '';
    const bodyLines = body.split('\n');
    let limitStart = -1, limitFence = null;
    for (let i = 0; i < bodyLines.length; i++) {
        const mark = bodyLines[i].match(/^\s*(`{3,}|~{3,})/);
        if (mark) {
            const char = mark[1][0];
            limitFence = limitFence === char ? null : limitFence || char;
        } else if (!limitFence && /^\*\*Limitations:\*\*/i.test(bodyLines[i])) limitStart = i;
    }
    if (limitStart >= 0 && !bodyLines.slice(limitStart+1).some(line => /^#{1,6}\s/.test(line))) {
        limitation = friendlyNotice(bodyLines.slice(limitStart).join('\n').replace(/^\*\*Limitations:\*\*\s*/i, ''));
        body = bodyLines.slice(0, limitStart).join('\n').trim();
    }
    if (!body && limitation) body = 'The requested analysis could not be completed.';
    // Old provider failure strings can occur in the answer itself, not just metadata.
    if (/^(?:Routing unavailable|(?:Cloudflare Workers AI|Groq|Ollama).*Routing unavailable)/i.test(body))
        body = friendlyNotice(body);
    return {body, limitation, hiddenEvidence, web: web.map((s, i) => ({...s, number:i+1, cited:used.has(s.url)})),
        knowledgeCount, documentCount};
}
