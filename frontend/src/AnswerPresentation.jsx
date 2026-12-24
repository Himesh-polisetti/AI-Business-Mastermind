import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { prepareAnswer, friendlyNotice, safeWebUrl, agentLabel, workStatus } from './presentation.js';

function Markdown({ content, streaming }) {
    return <div className="markdown">
        <ReactMarkdown remarkPlugins={[remarkGfm]} disallowedElements={['img']}
            components={{
                a: ({ node, href, children, ...props }) => {
                    const url = safeWebUrl(href);
                    if (!url || streaming) return <span>{children}</span>;
                    const citation = /^\d+$/.test(String(children));
                    return <a {...props} href={url} className={citation ? 'inline-citation' : undefined}
                        target="_blank" rel="noopener noreferrer" aria-label={citation ? 'Open source ' + children : undefined}>{children}</a>;
                },
                table: ({ node, ...props }) => <div className="table-wrapper" tabIndex={0} role="region" aria-label="Scrollable table"><table {...props}/></div>
            }}>{content}</ReactMarkdown>
    </div>;
}

export function AnswerPresentation({content, metadata = {}, streaming = false}) {
    const result = prepareAnswer(content, metadata, {streaming});
    const issues = [...new Set((Array.isArray(metadata?.quality_errors) ? metadata.quality_errors : []).map(friendlyNotice).filter(Boolean))];
    const partial = ['partial','calculation_partial','source_unavailable','failed','blocked'].includes(metadata?.quality_status);
    const sourcesCount = result.web.length + result.knowledgeCount + result.documentCount;
    return <>
        <Markdown content={result.body} streaming={streaming}/>
        {result.limitation && <div className="answer-notice"><strong>Limitations</strong><Markdown content={result.limitation} streaming={streaming}/></div>}
        {!streaming && (partial || issues.length > 0) && !result.limitation && <div className="answer-notice">
            <strong>{partial ? 'This answer is incomplete' : 'Review notes'}</strong>
            <p>Some information could not be completed or verified.</p>
        </div>}
        {!streaming && (issues.length > 0 || sourcesCount > 0 || typeof metadata?.total_api_ms === 'number') &&
            <div className="answer-footer">
                {sourcesCount > 0 && <details className="answer-sources">
                    <summary>Sources <span className="reference-count">{sourcesCount}</span></summary>
                    <div className="source-groups">
                        {result.knowledgeCount > 0 && <div className="source-group"><strong>Knowledge base</strong><span>{result.knowledgeCount} references consulted</span></div>}
                        {result.documentCount > 0 && <div className="source-group"><strong>Uploaded documents</strong><span>{result.documentCount} references consulted</span></div>}
                        {result.web.length > 0 && <div className="web-sources">
                            <strong>Web sources</strong>
                            <ol>{result.web.map(s => <li key={s.url}>
                                <a href={s.url} target="_blank" rel="noopener noreferrer">{s.title}</a>
                                <small>{new URL(s.url).hostname}{s.date ? ' · ' + s.date : ''}{s.cited ? ' · Cited in answer' : ' · Retrieved'}</small>
                            </li>)}</ol>
                        </div>}
                    </div>
                </details>}
                {issues.length > 0 && <details className="answer-review"><summary>Review notes</summary><ul>{issues.map(issue => <li key={issue}>{issue}</li>)}</ul></details>}
                {typeof metadata?.total_api_ms === 'number' && <span className="answer-time">{(metadata.total_api_ms / 1000).toFixed(1)}s</span>}
            </div>}
    </>;
}

function ActivityIcon({status}) {
    return status === 'started' ? <span className="activity-ring" aria-hidden="true"/> :
        <span className={'activity-mark ' + status} aria-hidden="true">{status==='completed'?'✓':status==='failed'?'!':'·'}</span>;
}

export function LiveProgress({status, activeAgents, retrievals, streamText, streamKind, liveSources}) {
    // Aggregate by activity category; the server may run several searches in parallel.
    const categories = new Map();
    for (const item of retrievals) {
        const previous = categories.get(item.label);
        const next = item.status || 'started';
        if (!previous || next === 'started' || previous.status !== 'started' && next === 'failed')
            categories.set(item.label, {label:item.label, status:next});
    }
    const activities = [...categories.values()];
    const agents = Object.entries(activeAgents);
    return <div className="live-panel">
        <div className="working-status" role="status" aria-live="polite" aria-atomic="true">
            <span className="thinking-dots" aria-hidden="true"><i/><i/><i/></span>
            <span key={status} className="working-label">{status || 'Preparing your answer'}<span aria-hidden="true">…</span></span>
        </div>
        {(activities.length > 0 || agents.length > 0) && <div className="activity-list" aria-label="Current activities">
            {activities.map(item => <div className="activity-row" key={item.label}>
                <ActivityIcon status={item.status}/><span>{item.label}</span><small>{workStatus(item.status)}</small>
            </div>)}
            {agents.length > 0 && <details className="agent-progress">
                <summary>Specialist agents <span>{agents.filter(([,a])=>a.status==='completed').length}/{agents.length} complete</span></summary>
                {agents.map(([name, info]) => <div className="activity-row" key={name}>
                    <ActivityIcon status={info.status}/><span>{agentLabel(name)}</span><small>{workStatus(info.status)}</small>
                </div>)}
            </details>}
        </div>}
        {streamText ? <article className="assistant streaming">
            <small>{streamKind === 'sections' ? 'Mastermind · Analysis in progress' : 'Mastermind · Draft in progress'}</small>
            <AnswerPresentation content={streamText} metadata={{sources:liveSources}} streaming/>
            <span className="stream-cursor" aria-hidden="true"/>
        </article> : null}
    </div>;
}
