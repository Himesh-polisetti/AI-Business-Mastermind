import test from 'node:test';
import assert from 'node:assert/strict';
import {prepareAnswer, publicStatus, retrievalLabel, friendlyNotice, safeWebUrl} from '../src/presentation.js';

const sources = [{type:'knowledge_base', source:'04_business/book.pdf#page=91', title:'book.pdf'},
    {type:'web', url:'https://example.org/report', title:'Market report'}];

test('legacy answer footers are hidden; web citations remain linked and knowledge paths remain only in original metadata', () => {
    const original = '## Market\n\nA finding [E01][E02].\n\n**Evidence references**\n- [E01] 04_business/book.pdf#page=91\n- [E02] https://example.org/report';
    const result = prepareAnswer(original, {sources});
    assert.match(result.body, /A finding \[1\]\(<https:\/\/example.org\/report>\)\./);
    assert.doesNotMatch(result.body, /E01|book\.pdf|Evidence references/);
    assert.equal(result.knowledgeCount, 1);
    assert.equal(result.web[0].cited, true);
    assert.match(original, /book\.pdf#page=91/);
});

test('backend citation index supports grouped citations even if a footer is absent', () => {
    const result = prepareAnswer('Fact [E01, E02].', {sources,web_citations:{E02:'https://example.org/report'}});
    assert.match(result.body, /\[1\]\(<https:\/\/example.org\/report>\)/);
    assert.doesNotMatch(result.body, /E01|E02/);
});

test('raw fallback excerpts stay out of main answer, limitations and finance are retained', () => {
    const answer = '## Retrieved evidence (not a completed analysis)\n\n- Excerpt [E01]: PDF noise\n- Excerpt [E02]: More noise\n\n## Calculated results\n\n| Result | Amount |\n|---|---|\n| Profit | ₹200 |\n\n**Limitations:** Report generation unavailable; retained completed evidence and calculations.\n\n**Evidence references**\n- [E01] book.pdf#page=91';
    const result = prepareAnswer(answer, {sources});
    assert.match(result.body, /could not complete a reliable explanation/);
    assert.match(result.body, /₹200/);
    assert.doesNotMatch(result.body, /PDF noise|book\.pdf|Excerpt/);
    assert.match(result.limitation, /could not be completed/);
});

test('normal formatting, math tables and code stay intact', () => {
    const original = '## Finance\n\n| Metric | Result |\n|---|---|\n| Margin | 40% |\n\n```txt\n**Evidence references**\n- [E01] sample.pdf\n\n**Limitations:** code example\n```\n\nInline `[E01]` remains.';
    assert.equal(prepareAnswer(original).body, original);
});

test('multiple section reference footers do not swallow later sections', () => {
    const content = '## First\nFact [E02].\n\n**Evidence references**\n- [E02] https://example.org/report\n\n## Second\nMore content.';
    const result = prepareAnswer(content, {sources});
    assert.match(result.body, /## Second\nMore content/);
    assert.doesNotMatch(result.body, /Evidence references/);
});

test('streaming suppresses incomplete footer and citation IDs', () => {
    const result = prepareAnswer('## Draft\nText [E01].\n\n**Evidence references**\n- [E01] book.pdf#pa', {sources}, {streaming:true});
    assert.equal(result.body, '## Draft\nText.');
});

test('bad links never become web citations', () => {
    assert.equal(safeWebUrl('javascript:alert(1)'), '');
    assert.equal(safeWebUrl('https://user:secret@example.org'), '');
    const result = prepareAnswer('Claim [E01].\n\n**Evidence references**\n- [E01] https://unknown.example/', {sources});
    assert.equal(result.body, 'Claim.');
});

test('public status and labels use generic user-facing terms', () => {
    assert.equal(publicStatus({node:'unified_synthesis', status:'Tavily model details'}),'Preparing your answer');
    assert.equal(publicStatus({node:'execute', status:'Using specialist agents'}),'Using specialist agents');
    assert.equal(retrievalLabel('web'), 'Web search');
    assert.equal(retrievalLabel('rag'), 'Knowledge base');
    assert.doesNotMatch(friendlyNotice('GroqError: Groq and Pinecone unavailable. Tavily failed.'), /Groq|Pinecone|Tavily/);
});

test('no technical citations or filename text removed from a user-requested code example', () => {
    const result = prepareAnswer('Use `report.pdf#page=1` as an example.');
    assert.equal(result.body, 'Use `report.pdf#page=1` as an example.');
});
