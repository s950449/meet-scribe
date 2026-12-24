// n8n Code node ("Run Once for Each Item"): meetscribe payload -> Slack text + file.
// Kept as a separate file so it can be reviewed; the workflow JSON embeds a copy.
const p = $json.body ?? $json;
if (p.source !== 'meetscribe') {
  throw new Error('Not a meetscribe payload');
}
// A line break inside a field could fake a heading or a list item, such as a decision
// nobody made. So each field goes on one line, and every line of the overview is
// quoted. The attached note keeps the breaks. Same output as meetscribe/slack.py.
const split = (s) =>
  String(s ?? '')
    .replace(/[\x00-\x08\x0e-\x1b\x1f\x7f-\x84\x86-\x9f]/g, '')
    .split(/[\n-\r\x1c-\x1e\x85\p{Zl}\p{Zp}]/u)
    .map((line) => line.trim())
    .filter(Boolean);
const clean = (s) => split(s).join(' ');
// Three backticks start a code block that runs on to the next three, over any headings.
const unfence = (s) => s.replace(/`(?=``)/g, '`\u200b');
const esc = (s) =>
  unfence(clean(s)).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const list = (items) => items.map((s) => `• ${esc(s)}`).join('\n');
const s = p.summary ?? {};
const lines = [`*${esc(p.title)}*  ${esc(p.started_at)}`];
if (p.participants?.length) lines.push(`參與者：${p.participants.map(esc).join('、')}`);
const overview = split(s.overview).map(esc);
if (overview.length) lines.push('', ...overview.map((l) => `> ${l}`));
if (s.key_points?.length) lines.push('', '*重點*', list(s.key_points));
if (s.decisions?.length) lines.push('', '*決議*', list(s.decisions));
if (s.action_items?.length) {
  lines.push('', '*待辦*');
  for (const a of s.action_items) {
    const owner = a.owner ? `（${esc(a.owner)}）` : '';
    const due = a.due ? ` — ${esc(a.due)}` : '';
    lines.push(`• ${esc(a.task)}${owner}${due}`);
  }
}
const markdown = p.note?.markdown ?? '';
return {
  json: { text: lines.join('\n'), title: clean(p.title), fileName: p.note?.filename ?? 'meeting.md' },
  binary: {
    note: {
      data: Buffer.from(markdown, 'utf8').toString('base64'),
      mimeType: 'text/markdown',
      fileName: p.note?.filename ?? 'meeting.md',
      fileExtension: 'md',
    },
  },
};
