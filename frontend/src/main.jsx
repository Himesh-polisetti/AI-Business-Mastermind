import React, { useState, useEffect, useRef } from 'react';
import { createRoot } from 'react-dom/client';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './style.css';

const API_BASE = '/api/v1/chat';

// Prevent the entire application from becoming a blank screen.
class ErrorBoundary extends React.Component {
    constructor(props) {
        super(props);
        this.state = { hasError: false };
    }

    static getDerivedStateFromError() {
        return { hasError: true };
    }

    componentDidCatch(error, info) {
        console.error('Application error:', error, info);
    }

    render() {
        if (this.state.hasError) {
            return (
                <div style={{ padding: '40px', textAlign: 'center' }}>
                    <h2>Something went wrong</h2>
                    <p>Please reload the application and try again.</p>
                    <button onClick={() => window.location.reload()}>
                        Reload application
                    </button>
                </div>
            );
        }

        return this.props.children;
    }
}

function normalizeContent(content) {
    if (typeof content === 'string') {
        return content;
    }

    if (content === null || content === undefined) {
        return '';
    }

    return JSON.stringify(content, null, 2);
}

async function readResponse(response) {
    const text = await response.text();

    let data;

    try {
        data = text ? JSON.parse(text) : null;
    } catch {
        throw new Error(
            `Invalid server response (${response.status})`
        );
    }

    if (!response.ok) {
        const detail = data?.detail || data?.error;

        throw new Error(
            detail
                ? normalizeContent(detail)
                : `Request failed (${response.status})`
        );
    }

    return data;
}

function App() {
    const [user, U] = useState(null);
    const [chats, H] = useState([]);
    const [cid, C] = useState(null);
    const [messages, M] = useState([]);
    const [q, Q] = useState('');
    const [busy, B] = useState(false);
    const [status, S] = useState('');
    const [error, E] = useState('');
    const [mode, A] = useState('');
    const [files, F] = useState([]);
    const [projects, setProjects] = useState([]);
    const [pid, setPid] = useState(null);
    const [savedFiles, setSavedFiles] = useState([]);
    const [guestFiles, setGuestFiles] = useState([]);
    const [useSaved, setUseSaved] = useState(false);
    const [imageMode, setImageMode] = useState('ocr');
    const [fullSummary, setFullSummary] = useState(false);
    const [sourceMode, setSourceMode] = useState('auto');
    const [edit, setEdit] = useState(null);
    const [managing, setManaging] = useState(false);
    const [fileRevision, setFileRevision] = useState(0);
    const [dark, D] = useState(false);
    const [sidebar, V] = useState(true);
    const [authBusy, setAuthBusy] = useState(false);
    const [signupChallenge, setSignupChallenge] = useState(null);
    const [otp, setOtp] = useState('');
    const [clock, setClock] = useState(Date.now());
    const [authNotice, setAuthNotice] = useState('');
    const [initializing, setInitializing] = useState(true);
    const [activeAgents, setActiveAgents] = useState({});
    const [retrievals, setRetrievals] = useState([]);
    const [liveSources, setLiveSources] = useState([]);
    const [streamText, setStreamText] = useState('');
    const [streamKind, setStreamKind] = useState('draft');

    const abort = useRef(null);
    const end = useRef(null);
    const picker = useRef(null);

    // ----------------------------------------
    // API helper
    // ----------------------------------------

    async function api(path, body, signal, method) {
        const hasBody = body !== undefined;
        const isForm = body instanceof FormData;

        const response = await fetch(API_BASE + path, {
            method: method || (hasBody ? 'POST' : 'GET'),
            credentials: 'same-origin',
            headers:
                hasBody && !isForm
                    ? { 'Content-Type': 'application/json' }
                    : {},
            body: hasBody
                ? isForm
                    ? body
                    : JSON.stringify(body)
                : undefined,
            signal
        });

        return readResponse(response);
    }

    // ----------------------------------------
    // Load saved chat history
    // ----------------------------------------

    async function load() {
        const [data, folderData] = await Promise.all([api('/history'), api('/projects')]);
        H(Array.isArray(data) ? data : []);
        setProjects(folderData);
    }

    // ----------------------------------------
    // Check existing login session
    // ----------------------------------------

    useEffect(() => {
        const controller = new AbortController();
        let active = true;

        async function initialize() {
            try {
                const response = await fetch(
                    API_BASE + '/me',
                    {
                        credentials: 'same-origin',
                        signal: controller.signal
                    }
                );

                // Guests do not need to sign in.
                if (response.status === 401) {
                    if (active) {
                        U(null);
                        H([]);
                    }
                    return;
                }

                const currentUser = await readResponse(response);

                if (!active) return;

                U(currentUser || null);

                if (currentUser) {
                    const history = await api(
                        '/history',
                        undefined,
                        controller.signal
                    );

                    if (active) {
                        H(Array.isArray(history) ? history : []);
                        const folderData = await api('/projects', undefined, controller.signal);
                        if (active) setProjects(folderData);
                    }
                }
            } catch (err) {
                if (active && err.name !== 'AbortError') {
                    console.error('Initialization error:', err);
                    E(err.message);
                }
            } finally {
                if (active) {
                    setInitializing(false);
                }
            }
        }

        initialize();

        return () => {
            active = false;
            controller.abort();
        };
    }, []);

    // ----------------------------------------
    // FIXED: Automatic chat scrolling
    // ----------------------------------------

    useEffect(() => {
        if (end.current) {
            end.current.scrollIntoView({
                behavior: 'smooth',
                block: 'end'
            });
        }

        // Do not return scrollIntoView or a Promise.
    }, [messages, status, error, streamText, activeAgents]);

    // Cancel an active request if App unmounts.
    useEffect(() => {
        return () => {
            if (abort.current) {
                abort.current.abort();
            }
        };
    }, []);

    // ----------------------------------------
    // Start a new conversation
    // ----------------------------------------

    function fresh(projectId = null) {
        C(null);
        setPid(projectId);
        setSavedFiles([]);
        setGuestFiles([]);
        setUseSaved(false);
        setFullSummary(false);
        setSourceMode("auto");
        M([]);
        Q('');
        F([]);
        E('');
        S('');
        setActiveAgents({});
        setRetrievals([]);
        setLiveSources([]);
        setStreamText('');
    }

    // ----------------------------------------
    // Sign in / Create account
    // ----------------------------------------

    useEffect(() => {
        if (mode !== 'verify') return;
        setClock(Date.now());
        const timer = setInterval(() => setClock(Date.now()), 1000);
        return () => clearInterval(timer);
    }, [mode]);

    function closeAuth(nextMode = '') {
        A(nextMode);
        E('');
        setSignupChallenge(null);
        setOtp('');
        setAuthNotice('');
    }

    function acceptChallenge(result, email) {
        const now = Date.now();
        if (!result?.verification_required || !result.challenge_id) {
            throw new Error('Invalid verification response. Please restart signup.');
        }
        setSignupChallenge({
            id: result.challenge_id, email,
            expiresAt: now + result.expires_in * 1000,
            resendAt: now + result.resend_after * 1000,
        });
        setClock(now);
        setOtp('');
        setAuthNotice('A verification code was sent. Check your inbox and spam folder.');
        A('verify');
    }

    async function resendCode() {
        if (authBusy || !signupChallenge || Date.now() < signupChallenge.resendAt) return;
        E('');
        setAuthNotice('');
        setAuthBusy(true);
        try {
            const result = await api('/signup/resend', {challenge_id: signupChallenge.id});
            acceptChallenge(result, signupChallenge.email);
        } catch (err) {
            E(err.message || 'Unable to resend code.');
        } finally {
            setAuthBusy(false);
        }
    }

    async function auth(e) {
        e.preventDefault();

        if (authBusy || busy) return;

        E('');
        setAuthBusy(true);

        const data = Object.fromEntries(
            new FormData(e.currentTarget)
        );

        try {
            if (mode === 'signup') {
                const pending = await api('/signup', data);
                acceptChallenge(pending, data.email);
                return; // Not signed in until server verifies the code.
            }

            if (mode === 'verify' && !signupChallenge) {
                throw new Error('Signup session is missing. Start again.');
            }
            const currentUser = mode === 'verify'
                ? await api('/signup/verify', {challenge_id: signupChallenge.id, code: otp})
                : await api('/signin', data);

            U(currentUser);
            fresh();
            closeAuth();

            try {
                await load();
            } catch (err) {
                E('Signed in, but chat history could not be loaded.');
                console.error(err);
            }
        } catch (err) {
            const message = err.message || '';
            if (message.toLowerCase().includes('legacy profiles')) {
                E('This email already exists. Older profiles may not have a password. Try signing in or use a new email.');
            } else if (message.toLowerCase().includes('email already exists')) {
                E('This email is already registered. Try signing in or use another email.');
            } else if (message.toLowerCase().includes('invalid email or password')) {
                E('Incorrect email or password. Please check your credentials.');
            } else {
                E(message || 'Authentication failed. Please try again.');
            }
        } finally {
            setAuthBusy(false);
        }
    }

    // ----------------------------------------
    // Sign out
    // ----------------------------------------

    async function signOut() {
        if (busy || authBusy) return;

        setAuthBusy(true);
        E('');

        try {
            await api('/signout', {});

            U(null);
            H([]);
            setProjects([]);
            fresh();
        } catch (err) {
            E(err.message || 'Unable to sign out.');
        } finally {
            setAuthBusy(false);
        }
    }

    // ----------------------------------------
    // Open an existing conversation
    // ----------------------------------------

    async function openChat(chat) {
        const chatId = chat.id;
        if (busy || authBusy) return;

        E('');

        try {
            const data = await api('/history/' + chatId);

            if (!Array.isArray(data)) {
                throw new Error('Invalid chat history response.');
            }

            M(data);
            C(chatId);
            setPid(chat.project_id || null);
            setUseSaved(false);
            setFullSummary(false);
            setGuestFiles([]);
            Q('');
            F([]);
        } catch (err) {
            E(err.message);
        }
    }

    // ----------------------------------------
    // Send a message
    // ----------------------------------------

    async function send(e) {
        e?.preventDefault();

        if (
            busy ||
            managing ||
            initializing ||
            authBusy ||
            abort.current ||
            (!q.trim() && !files.length)
        ) {
            return;
        }

        const question =
            q.trim() || 'Analyze this business report';

        const previous = messages;
        const selectedFiles = files;

        const controller = new AbortController();
        abort.current = controller;

        M([
            ...previous,
            {
                role: 'user',
                content:
                    question +
                    (selectedFiles.length
                        ? '\nAttachments: ' + selectedFiles.map(f => f.name).join(', ')
                        : '')
            }
        ]);

        Q('');
        B(true);
        E('');
        S('Connecting to Mastermind...');
        setActiveAgents({});
        setRetrievals([]);
        setLiveSources([]);
        setStreamText('');

        let reader = null;
        let timedOut = false;

        // Allow up to 5 minutes for local multi-agent execution.
        const timeout = setTimeout(() => {
            timedOut = true;
            controller.abort();
        }, 930000);

        try {
            const attachments = [];
            const warnings = [];
            for (const selectedFile of selectedFiles) {
                S('Reading ' + selectedFile.name + '...');
                const form = new FormData();
                form.append('file', selectedFile);
                form.append('image_mode', imageMode);
                form.append('question', question);
                const data = await api('/attachment', form, controller.signal);
                attachments.push(data.document);
                warnings.push(...(data.warnings || []));
            }
            const newGuestFiles = [...guestFiles, ...attachments].filter((d, i, arr) =>
                arr.findIndex(x => x.sha256 === d.sha256) === i
            );
            if (!user && newGuestFiles.length > 4) {
                throw new Error('Guest chats support up to four reusable files. Clear guest files or start a new chat.');
            }
            if (warnings.length) E(warnings.join(' '));

            if (controller.signal.aborted) {
                throw new DOMException(
                    'Request aborted',
                    'AbortError'
                );
            }

            S('Analyzing your question...');

            const response = await fetch(
                API_BASE + '/stream',
                {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: {
                        'Content-Type': 'application/json',
                        'Accept': 'text/event-stream'
                    },
                    body: JSON.stringify({
                        question,
                        conversation_id: cid,
                        business_memory: user ? {} : (previous.slice().reverse().find(m => m.role === "assistant" && m.metadata?.business_memory)?.metadata.business_memory || {}),
                        history: user
                            ? []
                            : previous.slice(-8).map(message => ({
                                role: message.role,
                                content: normalizeContent(
                                    message.content
                                ).slice(0, 12000)
                            })),
                        project_id: user ? pid : null,
                        attachments: user ? attachments : (useSaved ? newGuestFiles : attachments),
                        use_saved_documents: Boolean(user && useSaved),
                        document_mode: fullSummary && (attachments.length || useSaved) ? "full_summary" : "retrieve",
                        source_mode: sourceMode
                    }),
                    signal: controller.signal
                }
            );

            if (!response.ok) {
                await readResponse(response);
            }

            if (!response.body) {
                throw new Error(
                    'The server returned an empty response.'
                );
            }

            reader = response.body.getReader();

            const decoder = new TextDecoder();

            let buffer = '';
            let finished = false;
            let streamedSoFar = '';
            const deliveredSections = new Set();
            let collectedSources = [];

            function handleEvent(eventName, data) {
                if (!data || typeof data !== 'object') {
                    return;
                }

                if (eventName === 'status' || (!eventName && data.status)) {
                    if (data.status) {
                        S(normalizeContent(data.status));
                    }
                    if (Array.isArray(data.agents) && data.agents.length) {
                        setActiveAgents(prev => {
                            const next = { ...prev };
                            for (const a of data.agents) {
                                if (!next[a]) {
                                    next[a] = { status: 'queued' };
                                }
                            }
                            return next;
                        });
                    }
                    return;
                }

                if (eventName === 'agent') {
                    const name = data.agent;
                    if (name) {
                        setActiveAgents(prev => ({
                            ...prev,
                            [name]: {
                                status: data.status || 'started',
                                elapsed_ms: data.elapsed_ms,
                                count: data.count,
                                strategy: data.strategy
                            }
                        }));
                    }
                    return;
                }

                if (eventName === 'retrieval') {
                    setRetrievals(prev => {
                        const label = data.type === 'web'
                            ? 'Tavily Web'
                            : data.type === 'document' ? 'Private files' : (data.strategy ? data.strategy.replace(/_/g, ' ') : 'Knowledge Base');
                        const key = `${data.type}:${data.query || ''}`;
                        const existingIdx = prev.findIndex(item => item.key === key);
                        const entry = {
                            key,
                            type: data.type,
                            label,
                            status: data.status || 'started',
                            count: data.count,
                            elapsed_ms: data.elapsed_ms,
                            iterations: data.iterations
                        };
                        if (existingIdx >= 0) {
                            const next = [...prev];
                            next[existingIdx] = entry;
                            return next;
                        }
                        return [...prev.slice(-5), entry];
                    });
                    return;
                }

                if (eventName === 'sources') {
                    if (Array.isArray(data.sources)) {
                        collectedSources = data.sources;
                        setLiveSources(data.sources);
                    }
                    return;
                }

                if (eventName === 'section') {
                    if (typeof data.text === 'string' && !deliveredSections.has(data.id)) {
                        deliveredSections.add(data.id);
                        setStreamKind('sections');
                        streamedSoFar += (streamedSoFar ? '\n\n' : '') + (data.with_references || data.text);
                        setStreamText(streamedSoFar);
                    }
                    return;
                }

                if (eventName === 'token') {
                    setStreamKind('draft');
                    if (typeof data.delta === 'string' && data.delta) {
                        streamedSoFar += data.delta;
                        setStreamText(streamedSoFar);
                    }
                    return;
                }

                if (eventName === 'error' || data.error) {
                    throw new Error(
                        normalizeContent(data.error || 'Analysis failed.')
                    );
                }

                if (
                    (eventName === 'done' || data.answer !== undefined) &&
                    !finished
                ) {
                    const answer = normalizeContent(data.answer ?? streamedSoFar);
                    if (!answer.trim()) {
                        return;
                    }
                    finished = true;
                    const finalSources = Array.isArray(data.sources)
                        ? data.sources
                        : collectedSources;

                    M(old => [
                        ...old,
                        {
                            role: 'assistant',
                            content: answer,
                            metadata: {
                                business_memory: data.business_memory || {},
                                route: data.route,
                                complexity: data.complexity,
                                routing_method: data.routing_method,
                                review_status: data.review_status,
                                quality_status: data.quality_status,
                                quality_errors: data.quality_errors,
                                sections: data.sections,
                                first_section_ms: data.first_section_ms,
                                corrections: data.corrections,
                                intent: data.intent,
                                selected_agents: data.selected_agents,
                                rag_strategy: data.rag_strategy,
                                rag_iterations: data.rag_iterations,
                                sources: finalSources,
                                total_api_ms: data.timing?.total_api_ms,
                                trace_id: data.timing?.trace_id
                            }
                        }
                    ]);
                    setStreamText('');
                    setLiveSources([]);

                    if (data.conversation_id !== undefined) {
                        C(data.conversation_id);
                    }

                    if (Array.isArray(data.errors) && data.errors.length) {
                        E(
                            data.errors
                                .map(normalizeContent)
                                .join('; ')
                        );
                    }
                }
            }

            // Parse Server-Sent Events (event: + data:) frames cleanly across chunk boundaries.
            function processFrame(rawFrame) {
                const lines = rawFrame.split(/\r?\n/);
                let eventName = '';
                const dataLines = [];
                for (const line of lines) {
                    if (!line || line.startsWith(':')) continue;
                    if (line.startsWith('event:')) {
                        eventName = line.slice(6).trim();
                    } else if (line.startsWith('data:')) {
                        dataLines.push(line.slice(5).trimStart());
                    }
                }
                if (!dataLines.length) return;
                const payloadText = dataLines.join('\n');
                let parsed;
                try {
                    parsed = JSON.parse(payloadText);
                } catch {
                    throw new Error('Received an invalid stream frame from the server.');
                }
                handleEvent(eventName, parsed);
            }

            while (true) {
                const { done, value } = await reader.read();

                if (done) {
                    break;
                }

                buffer += decoder.decode(value, { stream: true });

                const frames = buffer.split(/\r?\n\r?\n/);
                buffer = frames.pop() || '';

                for (const frame of frames) {
                    if (frame.trim()) {
                        processFrame(frame);
                    }
                }
            }

            buffer += decoder.decode();
            if (buffer.trim()) {
                processFrame(buffer);
            }

            if (!finished) {
                throw new Error(
                    'Connection ended before an answer arrived.'
                );
            }

            F([]);
            setFullSummary(false);
            setUseSaved(false);
            if (attachments.length) {
                if (!user) setGuestFiles(newGuestFiles);
                setFileRevision(v => v + 1);
            }
            // Only authenticated users have saved chat history.
            if (user && !controller.signal.aborted) {
                try {
                    await load();
                } catch (err) {
                    console.error(
                        'Chat history refresh failed:',
                        err
                    );

                    E(
                        'Answer received, but chat history could not be refreshed.'
                    );
                }
            }
        } catch (err) {
            console.error('Chat request error:', err);

            if (timedOut) {
                E(
                    'The AI request timed out. Try a shorter or simpler question.'
                );
            } else if (err.name === 'AbortError') {
                E('Generation stopped.');
            } else {
                E(
                    err.message ||
                    'Something went wrong. Please try again.'
                );
            }
        } finally {
            clearTimeout(timeout);

            if (reader) {
                try {
                    await reader.cancel();
                } catch {
                    // The stream may already be closed.
                }

                try {
                    reader.releaseLock();
                } catch {
                    // The reader may already be released.
                }
            }

            B(false);
            S('');
            setStreamText('');
            abort.current = null;
        }
    }

    // ----------------------------------------
    // Stop generation
    // ----------------------------------------

    function stopGeneration() {
        if (abort.current) {
            S('Stopping generation...');
            abort.current.abort();
        }
    }

    // ----------------------------------------
    // User interface
    // ----------------------------------------

    useEffect(() => {
        if (!user || (!pid && !cid)) { setSavedFiles([]); return; }
        const controller = new AbortController();
        const query = pid ? '?project_id=' + encodeURIComponent(pid) : '?conversation_id=' + encodeURIComponent(cid);
        api('/files' + query, undefined, controller.signal)
            .then(data => { if (!controller.signal.aborted) setSavedFiles(data); })
            .catch(err => { if (!controller.signal.aborted) E(err.message); });
        return () => controller.abort();
    }, [user, pid, cid, fileRevision]);

    const locked = busy || authBusy || initializing || managing;
    async function manageSubmit(e) {
        e.preventDefault();
        if (!edit || locked) return;
        setManaging(true);
        E('');
        try {
            if (edit.type === 'project') {
                const result = await api(edit.id ? '/projects/' + edit.id : '/projects',
                    {name: edit.name, description: edit.description}, undefined, edit.id ? 'PATCH' : 'POST');
                if (!edit.id) fresh(result.id);
            } else {
                const payload = edit.type === 'rename' ? {title: edit.name} : {project_id: edit.projectId || null};
                const result = await api('/history/' + edit.id, payload, undefined, 'PATCH');
                if (cid === edit.id && edit.type === 'move') {
                    setPid(result.project_id);
                    setUseSaved(false);
                }
            }
            await load();
            setEdit(null);
        } catch (err) { E(err.message); }
        finally { setManaging(false); }
    }

    async function removeProject(project) {
        if (locked || !window.confirm('Delete this folder? Chats and their documents will be kept under Your chats.')) return;
        setManaging(true);
        try {
            await api('/projects/' + project.id, undefined, undefined, 'DELETE');
            if (pid === project.id) { setPid(null); setUseSaved(false); }
            await load();
        } catch (err) { E(err.message); }
        finally { setManaging(false); }
    }

    async function removeSavedFile(item) {
        if (locked || !window.confirm('Remove this saved file from future retrieval? Previous answers will remain.')) return;
        setManaging(true);
        try {
            await api('/files/' + item.id, undefined, undefined, 'DELETE');
            setFileRevision(v => v + 1);
        } catch (err) { E(err.message); }
        finally { setManaging(false); }
    }

    function chatRow(chat) {
        return <div className={'chat-row' + (cid === chat.id ? ' selected' : '')} key={chat.id}>
            <button className="chat-title" title={chat.title} disabled={locked} onClick={() => openChat(chat)}>{chat.title || 'Untitled chat'}</button>
            <button className="small-action" title="Rename chat" aria-label={'Rename ' + chat.title} disabled={locked}
                onClick={() => { E(''); setEdit({type:'rename', id:chat.id, name:chat.title}); }}>✎</button>
            <button className="small-action" title="Move chat to project" aria-label={'Move ' + chat.title} disabled={locked}
                onClick={() => { E(''); setEdit({type:'move', id:chat.id, projectId:chat.project_id || ''}); }}>↪</button>
        </div>;
    }

    return (
        <main className={dark ? 'dark' : ''}>

            {/* Sidebar */}
            {sidebar && (
                <aside>
                    <div className="brand">
                        Mastermind

                        <button
                            onClick={() => V(false)}
                            aria-label="Close sidebar"
                        >
                            ‹
                        </button>
                    </div>

                    <button
                        disabled={busy || authBusy || initializing}
                        onClick={() => fresh(null)}
                    >
                        ＋ New chat
                    </button>

                    {user ? <>
                        <div className="sidebar-heading">
                            <small>Projects</small>
                            <button className="small-action" disabled={locked} aria-label="Create project" title="Create project"
                                onClick={() => { E(''); setEdit({type:'project', name:'', description:''}); }}>＋</button>
                        </div>
                        {projects.map(project => <details className="project-group" key={project.id} open={pid === project.id || undefined}>
                            <summary title={project.name}>📁 {project.name}</summary>
                            <div className="project-actions">
                                <button disabled={locked} onClick={() => fresh(project.id)}>＋ Chat</button>
                                <button disabled={locked} title="Edit project" onClick={() => { E(''); setEdit({type:'project', id:project.id, name:project.name, description:project.description}); }}>✎</button>
                                <button disabled={locked} title="Delete project" onClick={() => removeProject(project)}>×</button>
                            </div>
                            {chats.filter(chat => chat.project_id === project.id).map(chatRow)}
                        </details>)}
                        <small>Your chats</small>
                        {chats.filter(chat => !chat.project_id).map(chatRow)}
                    </> : <small>Guest session · not saved</small>}

                    <div className="bottom">
                        {user ? (
                            <>
                                <span>{user.name}</span>

                                <button
                                    disabled={busy || authBusy}
                                    onClick={signOut}
                                >
                                    Sign out
                                </button>
                            </>
                        ) : (
                            <>
                                <button
                                    disabled={
                                        busy ||
                                        authBusy ||
                                        initializing
                                    }
                                    onClick={() => {
                                        E('');
                                        closeAuth('signin');
                                    }}
                                >
                                    Sign in
                                </button>

                                <button
                                    disabled={
                                        busy ||
                                        authBusy ||
                                        initializing
                                    }
                                    onClick={() => {
                                        E('');
                                        closeAuth('signup');
                                    }}
                                >
                                    Create account
                                </button>
                            </>
                        )}
                    </div>
                </aside>
            )}

            {/* Main chat area */}
            <section>
                <header>
                    {!sidebar && (
                        <button
                            onClick={() => V(true)}
                            aria-label="Open sidebar"
                        >
                            ☰
                        </button>
                    )}

                    <div className="header-title"><b>AI Business Mastermind</b>
                        {pid && <small>{projects.find(p => p.id === pid)?.name || 'Project'}</small>}
                    </div>

                    <button
                        onClick={() => D(!dark)}
                        aria-label="Toggle theme"
                    >
                        {dark ? '☀' : '☾'}
                    </button>
                </header>

                {/* Chat messages */}
                <div className="thread">

                    {!messages.length && (
                        <div className="welcome">
                            <div className="mark">✳</div>

                            <h1>
                                What business can we build today?
                            </h1>

                            <p>
                                Ask anything about business.
                            </p>
                        </div>
                    )}

                    {messages.map((message, index) => (
                        <article
                            key={index}
                            className={
                                message.role === 'user'
                                    ? 'user'
                                    : 'assistant'
                            }
                        >
                            <small>
                                {message.role === 'user'
                                    ? 'You'
                                    : 'Mastermind'}
                            </small>

                            {message.role === 'assistant' ? (
                                <>
                                    <div className="markdown" style={{ whiteSpace: 'normal' }}>
                                        <ReactMarkdown
                                            remarkPlugins={[remarkGfm]}
                                            disallowedElements={['img']}
                                            components={{
                                                a: ({ node, ...props }) => (
                                                    <a {...props} target="_blank" rel="noopener noreferrer" />
                                                ),
                                                table: ({ node, ...props }) => (
                                                    <div className="table-wrapper"><table {...props} /></div>
                                                )
                                            }}
                                        >
                                            {normalizeContent(message.content)}
                                        </ReactMarkdown>
                                    </div>
                                    {message.metadata && (
                                        <div className="msg-meta">
                                            <div className="meta-badges">
                                                {message.metadata.route && (
                                                    <span className="badge">{message.metadata.route}</span>
                                                )}
                                                {message.metadata.intent && ['clarification', 'brainstorm', 'followup'].includes(message.metadata.intent) && (
                                                    <span className="badge">{message.metadata.intent}</span>
                                                )}
                                                {message.metadata.routing_method && (
                                                    <span className="badge">{message.metadata.routing_method}</span>
                                                )}
                                                {message.metadata.quality_status && <span className="badge">Quality: {message.metadata.quality_status.replace(/_/g, " ")}</span>}
                                                {message.metadata.quality_errors?.length > 0 && (
                                                    <details className="source-method">
                                                        <summary>Quality limitations</summary>
                                                        <ul>{message.metadata.quality_errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
                                                    </details>
                                                )}
                                                {message.metadata.rag_strategy && (
                                                    <span className="badge">
                                                        {message.metadata.rag_strategy.replace(/_/g, ' ')}
                                                        {message.metadata.rag_iterations > 1 ? ` (${message.metadata.rag_iterations}x)` : ''}
                                                    </span>
                                                )}
                                                {typeof message.metadata.total_api_ms === 'number' && (
                                                    <span className="badge">
                                                        {(message.metadata.total_api_ms / 1000).toFixed(1)}s
                                                    </span>
                                                )}
                                            </div>
                                            {Array.isArray(message.metadata.sources) && message.metadata.sources.length > 0 && (
                                                <details className="sources-box">
                                                    <summary>
                                                        Sources & evidence ({message.metadata.sources.length})
                                                    </summary>
                                                    <ul>
                                                        {message.metadata.sources.map((src, sIdx) => (
                                                            <li key={sIdx}>
                                                                <span className="source-tag">{src.type || src.agent}</span>{' '}
                                                                {src.url ? (
                                                                    <a href={src.url} target="_blank" rel="noopener noreferrer">
                                                                        {src.title || src.url}
                                                                    </a>
                                                                ) : (
                                                                    <span>{src.title || src.source}</span>
                                                                )}
                                                                {src.retrieval_method && (
                                                                    <span className="source-method"> · {src.retrieval_method}</span>
                                                                )}
                                                            </li>
                                                        ))}
                                                    </ul>
                                                </details>
                                            )}
                                        </div>
                                    )}
                                </>
                            ) : (
                                <div className="user-text" style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                                    {normalizeContent(message.content)}
                                </div>
                            )}
                        </article>
                    ))}

                    {initializing && (
                        <p className="status" role="status">
                            ◌ Initializing...
                        </p>
                    )}

                    {busy && (
                        <div className="live-panel" role="status">
                            <p className="status">
                                ◌ {status || 'Thinking...'}
                            </p>
                            {Object.keys(activeAgents).length > 0 && (
                                <div className="meta-badges">
                                    {Object.entries(activeAgents).map(([agentName, info]) => (
                                        <span
                                            key={agentName}
                                            className={`badge agent-${info.status || 'queued'}`}
                                        >
                                            {info.status === 'completed' ? '✓ ' : info.status === 'failed' ? '✗ ' : '◌ '}
                                            {agentName}
                                            {typeof info.elapsed_ms === 'number'
                                                ? ` ${(info.elapsed_ms / 1000).toFixed(1)}s`
                                                : ''}
                                        </span>
                                    ))}
                                </div>
                            )}
                            {retrievals.length > 0 && (
                                <div className="meta-badges">
                                    {retrievals.map(item => (
                                        <span
                                            key={item.key}
                                            className={`badge agent-${item.status || 'started'}`}
                                        >
                                            {item.label}
                                            {typeof item.count === 'number' ? ` · ${item.count}` : ''}
                                        </span>
                                    ))}
                                </div>
                            )}
                            {streamText && (
                                <article className="assistant streaming">
                                    <small>Mastermind · {streamKind === 'sections' ? 'Assessed sections · more analysis in progress' : 'Generating draft · review pending'}</small>
                                    <div className="markdown" style={{ whiteSpace: 'normal' }}>
                                        <ReactMarkdown
                                            remarkPlugins={[remarkGfm]}
                                            disallowedElements={['img']}
                                            components={{
                                                a: ({ children }) => <span>{children}</span>,
                                                table: ({ node, ...props }) => (
                                                    <div className="table-wrapper"><table {...props} /></div>
                                                )
                                            }}
                                        >
                                            {streamText}
                                        </ReactMarkdown>
                                    </div>
                                </article>
                            )}
                            {!streamText && liveSources.length > 0 && (
                                <small className="source-method">
                                    {liveSources.length} source(s) collected — preparing answer…
                                </small>
                            )}
                        </div>
                    )}

                    {error && !mode && (
                        <p role="alert" className="error">
                            {error}
                        </p>
                    )}

                    <div ref={end} />
                </div>

                {/* Single chat input */}
                <form
                    className="composer"
                    onSubmit={send}
                >
                    {files.length > 0 && <div className="file-list">
                        {files.map((item, i) => <div className="file-chip" key={i}>{item.name}
                            <button type="button" disabled={busy} aria-label={'Remove '+item.name} onClick={() => F(old => old.filter((_, n) => n !== i))}>×</button>
                        </div>)}
                        {files.some(item => /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(item.name)) && <label className="file-option">
                            Image mode <select value={imageMode} disabled={busy} onChange={e => setImageMode(e.target.value)}>
                                <option value="ocr">Extract text (OCR)</option>
                                <option value="vision">Visual analysis (local vision model)</option>
                            </select>
                        </label>}
                    </div>}
                    {(savedFiles.length > 0 || guestFiles.length > 0) && <details className="saved-files">
                        <summary>{pid ? 'Project' : 'Chat'} files ({user ? savedFiles.length : guestFiles.length})</summary>
                        {user ? savedFiles.map(item => <div className="file-chip" key={item.id}>
                            {item.filename} <small>{item.chunks} chunks</small>
                            <button type="button" disabled={locked} aria-label={'Delete '+item.filename} onClick={() => removeSavedFile(item)}>×</button>
                        </div>) : <><small>{guestFiles.map(item => item.filename).join(', ')}</small>
                            <button type="button" disabled={locked} onClick={() => {setGuestFiles([]); setUseSaved(false);}}>Clear guest files</button></>}
                    </details>}
                    {(savedFiles.length > 0 || guestFiles.length > 0) && <label className="file-option">
                        <input type="checkbox" checked={useSaved} disabled={locked} onChange={e => setUseSaved(e.target.checked)}/>
                        Use saved {pid ? 'project' : 'chat'} files in next answer
                    </label>}

                    {(files.length > 0 || (useSaved && (savedFiles.length > 0 || guestFiles.length > 0))) && <label className="file-option">
                        <input type="checkbox" checked={fullSummary} disabled={locked} onChange={e => setFullSummary(e.target.checked)}/>
                        Full summary (up to 24 chunks; slower)
                    </label>}
                    <label className="file-option">Sources
                        <select aria-label="Source mode" value={sourceMode} disabled={locked} onChange={e => setSourceMode(e.target.value)}>
                            <option value="auto">Automatic</option>
                            <option value="knowledge">Knowledge Base (Pinecone only)</option>
                            <option value="web">Web Search only</option>
                            <option value="document">Uploaded Documents only</option>
                            <option value="none">Direct Chat</option>
                        </select>
                    </label>
                    <textarea
                        aria-label="Message"
                        placeholder="Ask anything about business…"
                        value={q}
                        onChange={e => Q(e.target.value)}
                        disabled={initializing || authBusy}
                        onKeyDown={e => {
                            if (
                                e.key === 'Enter' &&
                                !e.shiftKey &&
                                !e.nativeEvent.isComposing
                            ) {
                                e.preventDefault();

                                if (!busy) {
                                    send(e);
                                }
                            }
                        }}
                    />

                    <div className="actions">

                        <input
                            ref={picker}
                            hidden
                            type="file"
                            accept=".pdf,.txt,.md,.csv,.json,.docx,.xlsx,.pptx,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                            multiple
                            onChange={e => {
                                const selected = Array.from(e.target.files || []);
                                if (selected.length + files.length > 4) {
                                    E('Attach up to four files per message.');
                                } else if (selected.some(f => f.size > 15 * 1024 * 1024)) {
                                    E('Each file must be 15 MB or smaller.');
                                } else {
                                    F(old => [...old, ...selected]);
                                    E('');
                                }

                                e.target.value = '';
                            }}
                        />

                        <button
                            type="button"
                            disabled={
                                busy ||
                                initializing ||
                                authBusy
                            }
                            aria-label="Attach files"
                            onClick={() => {
                                picker.current?.click();
                            }}
                        >
                            ＋
                        </button>

                        <span>
                            {user
                                ? 'Chats saved to your account'
                                : 'Guest chats are not saved'}
                        </span>

                        {busy ? (
                            <button
                                type="button"
                                onClick={stopGeneration}
                            >
                                ■ Stop
                            </button>
                        ) : (
                            <button
                                type="submit"
                                className="send"
                                disabled={
                                    initializing ||
                                    authBusy ||
                                    (!q.trim() && !files.length)
                                }
                                aria-label="Send"
                            >
                                ↑
                            </button>
                        )}
                    </div>
                </form>

                <footer>
                    AI-generated business insights require verification.
                </footer>
            </section>

            {edit && <div className="overlay"><form className="modal" onSubmit={manageSubmit}>
                <button type="button" disabled={managing} onClick={() => {setEdit(null); E('');}}>×</button>
                <h2>{edit.type === 'project' ? (edit.id ? 'Edit project' : 'New project') : edit.type === 'rename' ? 'Rename chat' : 'Move chat'}</h2>
                {edit.type === 'move' ? <select value={edit.projectId} disabled={managing} onChange={e => setEdit({...edit, projectId:e.target.value})}>
                    <option value="">Your chats (no project)</option>
                    {projects.map(p => <option value={p.id} key={p.id}>{p.name}</option>)}
                </select> : <input required maxLength={edit.type === 'project' ? 120 : 200} autoFocus
                    placeholder={edit.type === 'project' ? 'Project name' : 'Chat title'} value={edit.name}
                    onChange={e => setEdit({...edit, name:e.target.value})}/>}
                {edit.type === 'project' && <textarea placeholder="Business details, goals, or instructions (optional)"
                    maxLength={2000} rows={4} value={edit.description} onChange={e => setEdit({...edit, description:e.target.value})}/>}
                {error && <p className="error" role="alert">{error}</p>}
                <button type="submit" className="send" disabled={managing}>{managing ? 'Saving…' : 'Save'}</button>
            </form></div>}

            {/* Email-verified signup / existing account sign-in */}
            {mode && (
                <div className="overlay">
                    <form key={mode} className="modal auth-modal" onSubmit={auth} role="dialog"
                          aria-modal="true" aria-labelledby="auth-title">
                        <button type="button" aria-label="Close authentication" disabled={authBusy}
                                onClick={() => closeAuth()}>×</button>
                        <h2 id="auth-title">{mode === 'signin' ? 'Sign in' : mode === 'verify' ? 'Verify your email' : 'Create account'}</h2>
                        {mode === 'verify' ? (
                            <>
                                <p className="auth-copy">Enter the six-digit code sent to <strong>{signupChallenge?.email}</strong>.</p>
                                <label htmlFor="signup-otp">Verification code</label>
                                <input id="signup-otp" name="code" className="otp-input" type="text"
                                       inputMode="numeric" autoComplete="one-time-code" autoFocus
                                       placeholder="000000" value={otp} maxLength={6} minLength={6}
                                       pattern="[0-9]{6}" required disabled={authBusy}
                                       onChange={e => setOtp(e.target.value.replace(/[^0-9]/g, '').slice(0, 6))} />
                                <small className="otp-expiry">{
                                    clock >= signupChallenge?.expiresAt ? 'Code expired. Request a new one.'
                                      : 'Expires in ' + Math.floor(Math.max(0, Math.ceil((signupChallenge.expiresAt - clock) / 1000)) / 60) + ':' +
                                        String(Math.max(0, Math.ceil((signupChallenge.expiresAt - clock) / 1000)) % 60).padStart(2, '0')
                                }</small>
                                {authNotice && <p className="auth-notice" role="status">{authNotice}</p>}
                                <button type="submit" className="send" disabled={authBusy || otp.length !== 6 || clock >= signupChallenge?.expiresAt}>
                                    {authBusy ? 'Verifying…' : 'Verify and create account'}
                                </button>
                                <button type="button" disabled={authBusy || !signupChallenge || clock < signupChallenge.resendAt} onClick={resendCode}>
                                    {clock < signupChallenge?.resendAt ? 'Resend in ' + Math.ceil((signupChallenge.resendAt - clock) / 1000) + 's' : 'Resend code'}
                                </button>
                                <button type="button" disabled={authBusy} onClick={() => closeAuth('signup')}>Change email / start again</button>
                            </>
                        ) : (
                            <>
                                {mode === 'signup' && <input aria-label="Name" name="name" placeholder="Name" autoComplete="name" maxLength={120} required />}
                                <input aria-label="Email" name="email" type="email" placeholder="Email" autoComplete="email" required />
                                <input aria-label="Password" name="password" type="password" placeholder="Password (8+ characters)"
                                       autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} minLength={8} maxLength={128} required />
                                <button type="submit" className="send" disabled={authBusy}>
                                    {authBusy ? 'Please wait…' : mode === 'signup' ? 'Send verification code' : 'Sign in'}
                                </button>
                                {mode === 'signin'
                                    ? <button type="button" disabled={authBusy} onClick={() => closeAuth('signup')}>Create account</button>
                                    : <button type="button" disabled={authBusy} onClick={() => closeAuth('signin')}>Already have an account? Sign in</button>}
                            </>
                        )}
                        {error && <p role="alert" className="error">{error}</p>}
                        <button type="button" disabled={authBusy} onClick={() => closeAuth()}>Continue as guest</button>
                    </form>
                </div>
            )}
        </main>
    );
}

// ----------------------------------------
// Render application
// ----------------------------------------

createRoot(
    document.getElementById('root')
).render(
    <ErrorBoundary>
        <App />
    </ErrorBoundary>
);
