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
    const [file, F] = useState(null);
    const [dark, D] = useState(false);
    const [sidebar, V] = useState(true);
    const [authBusy, setAuthBusy] = useState(false);
    const [initializing, setInitializing] = useState(true);

    const abort = useRef(null);
    const end = useRef(null);
    const picker = useRef(null);

    // ----------------------------------------
    // API helper
    // ----------------------------------------

    async function api(path, body, signal) {
        const hasBody = body !== undefined;
        const isForm = body instanceof FormData;

        const response = await fetch(API_BASE + path, {
            method: hasBody ? 'POST' : 'GET',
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
        const data = await api('/history');

        H(Array.isArray(data) ? data : []);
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
    }, [messages, status, error]);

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

    function fresh() {
        C(null);
        M([]);
        Q('');
        F(null);
        E('');
        S('');
    }

    // ----------------------------------------
    // Sign in / Create account
    // ----------------------------------------

    async function auth(e) {
        e.preventDefault();

        if (authBusy || busy) return;

        E('');
        setAuthBusy(true);

        const data = Object.fromEntries(
            new FormData(e.currentTarget)
        );

        try {
            const currentUser = await api('/' + mode, data);

            U(currentUser);
            fresh();
            A('');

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

    async function openChat(chatId) {
        if (busy || authBusy) return;

        E('');

        try {
            const data = await api('/history/' + chatId);

            if (!Array.isArray(data)) {
                throw new Error('Invalid chat history response.');
            }

            M(data);
            C(chatId);
            Q('');
            F(null);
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
            initializing ||
            authBusy ||
            abort.current ||
            (!q.trim() && !file)
        ) {
            return;
        }

        const question =
            q.trim() || 'Analyze this business report';

        const previous = messages;
        const selectedFile = file;

        const controller = new AbortController();
        abort.current = controller;

        M([
            ...previous,
            {
                role: 'user',
                content:
                    question +
                    (selectedFile
                        ? '\nAttachment: ' + selectedFile.name
                        : '')
            }
        ]);

        Q('');
        B(true);
        E('');
        S('Connecting to Mastermind...');

        let reader = null;
        let timedOut = false;

        // Allow up to 10 minutes for local multi-agent execution.
        const timeout = setTimeout(() => {
            timedOut = true;
            controller.abort();
        }, 600000);

        try {
            let document = null;

            // Upload and extract attached business report.
            if (selectedFile) {
                S('Reading attached document...');

                const form = new FormData();
                form.append('file', selectedFile);

                const data = await api(
                    '/attachment',
                    form,
                    controller.signal
                );

                document = data?.text || null;

                if (data?.truncated) {
                    E(
                        'Only the first 6,500 characters of the report are analyzed.'
                    );
                }

                F(null);
            }

            if (controller.signal.aborted) {
                throw new DOMException(
                    'Request aborted',
                    'AbortError'
                );
            }

            S('Analyzing your question...');

            const response = await fetch(
                API_BASE + '/ask',
                {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        question,
                        conversation_id: cid,
                        history: user
                            ? []
                            : previous.slice(-8).map(message => ({
                                role: message.role,
                                content: normalizeContent(
                                    message.content
                                ).slice(0, 12000)
                            })),
                        document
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

            // Handle individual JSON workflow events.
            function processLine(line) {
                if (!line.trim()) return;

                let data;

                try {
                    data = JSON.parse(line);
                } catch {
                    throw new Error(
                        'Received an invalid response from the AI server.'
                    );
                }

                if (!data || typeof data !== 'object') {
                    return;
                }

                if (data.status) {
                    S(normalizeContent(data.status));
                }

                if (data.error) {
                    throw new Error(
                        normalizeContent(data.error)
                    );
                }

                if (
                    !finished &&
                    data.answer !== undefined &&
                    data.answer !== null
                ) {
                    const answer = normalizeContent(data.answer);

                    if (!answer.trim()) {
                        return;
                    }

                    finished = true;

                    M(old => [
                        ...old,
                        {
                            role: 'assistant',
                            content: answer
                        }
                    ]);

                    if (data.conversation_id !== undefined) {
                        C(data.conversation_id);
                    }

                    if (Array.isArray(data.errors) &&
                        data.errors.length) {
                        E(
                            data.errors
                                .map(normalizeContent)
                                .join('; ')
                        );
                    }
                }
            }

            // Read streamed workflow progress and final answer.
            while (true) {
                const { done, value } = await reader.read();

                if (done) {
                    break;
                }

                buffer += decoder.decode(value, {
                    stream: true
                });

                const lines = buffer.split('\n');

                buffer = lines.pop() || '';

                for (const line of lines) {
                    processLine(line);
                }
            }

            // Flush remaining decoder content.
            buffer += decoder.decode();

            if (buffer.trim()) {
                processLine(buffer);
            }

            if (!finished) {
                throw new Error(
                    'Connection ended before an answer arrived.'
                );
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
                        onClick={fresh}
                    >
                        ＋ New chat
                    </button>

                    <small>
                        {user
                            ? 'Your chats'
                            : 'Guest session · not saved'}
                    </small>

                    {user && chats.map(chat => (
                        <button
                            disabled={busy || authBusy}
                            key={chat.id}
                            onClick={() => openChat(chat.id)}
                        >
                            {chat.title || 'Untitled chat'}
                        </button>
                    ))}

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
                                        A('signin');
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
                                        A('signup');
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

                    <b>AI Business Mastermind</b>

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
                        <p className="status" role="status">
                            ◌ {status || 'Thinking...'}
                        </p>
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
                    {file && (
                        <div>
                            {file.name}

                            <button
                                type="button"
                                disabled={busy}
                                onClick={() => F(null)}
                                aria-label="Remove attachment"
                            >
                                ×
                            </button>
                        </div>
                    )}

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
                            accept=".pdf,.txt,.md"
                            onChange={e => {
                                const selected =
                                    e.target.files?.[0];

                                if (selected) {
                                    F(selected);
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
                            aria-label="Attach report"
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
                                    (!q.trim() && !file)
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

            {/* Optional authentication modal */}
            {mode && (
                <div className="overlay">
                    <form
                        className="modal"
                        onSubmit={auth}
                    >
                        <button
                            type="button"
                            disabled={authBusy}
                            onClick={() => {
                                A('');
                                E('');
                            }}
                        >
                            ×
                        </button>

                        <h2>
                            {mode === 'signin'
                                ? 'Sign in'
                                : 'Create account'}
                        </h2>

                        {mode === 'signup' && (
                            <input
                                name="name"
                                placeholder="Name"
                                autoComplete="name"
                                required
                            />
                        )}

                        <input
                            name="email"
                            type="email"
                            placeholder="Email"
                            autoComplete="email"
                            required
                        />

                        <input
                            name="password"
                            type="password"
                            placeholder="Password (8+ characters)"
                            autoComplete={
                                mode === 'signin'
                                    ? 'current-password'
                                    : 'new-password'
                            }
                            minLength={8}
                            required
                        />

                        <button
                            type="submit"
                            className="send"
                            disabled={authBusy}
                        >
                            {authBusy
                                ? 'Please wait...'
                                : 'Continue'}
                        </button>

                        {error && (
                            <p role="alert" className="error">
                                {error}
                            </p>
                        )}

                        <button
                            type="button"
                            disabled={authBusy}
                            onClick={() => {
                                A('');
                                E('');
                            }}
                        >
                            Continue as guest
                        </button>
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
