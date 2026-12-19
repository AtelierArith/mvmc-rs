// Only the reviewed list can trigger lookups. Never evaluate issue text.
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const parent = 1352;
export const required = [
  1339, 1340, 1341, 1342, 1346, 1350, 1359, 1356,
  1336, 1337, 1353, 1358, 1360, 1355, 1365, 1354, 1357,
];

export function reconcile(issue, children) {
  const missing = new Set(required);
  let complete = true;
  const body = issue.body.replace(/^- \[[ xX]\] #([0-9]+)\b/gm, (line, id) => {
    const number = Number(id);
    const child = children.get(number);
    if (!missing.delete(number) || !child || child.pull_request) {
      complete = false;
      return line;
    }
    const done = child.state === 'closed' && child.state_reason === 'completed';
    if (!done) complete = false;
    return done ? '- [x] #' + id : '- [ ] #' + id;
  });
  const valid = missing.size === 0 && (body.match(/^\s*[-*+] \[[ xX]\]/gm) ?? []).length === required.length;
  const patch = {};
  if (valid && body !== issue.body) patch.body = body;
  if (valid && complete) {
    if (issue.state !== 'closed' || issue.state_reason !== 'completed') {
      patch.state = 'closed';
      patch.state_reason = 'completed';
    }
  } else if (issue.state === 'closed') {
    patch.state = 'open';
    patch.state_reason = 'reopened';
  }
  return { valid, patch };
}

function api(number, patch) {
  const args = ['api', 'repos/AtelierArith/mvmc-rs/issues/' + number];
  if (patch) args.push('--method', 'PATCH', '--input', '-');
  return JSON.parse(execFileSync('gh', args, { input: JSON.stringify(patch), encoding: 'utf8' }));
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const children = new Map(required.map(id => [id, api(id)]));
  // Read the parent last, preserving prose added during child lookups.
  const { valid, patch } = reconcile(api(parent), children);
  console.log('Changed fields:', Object.keys(patch));
  if (Object.keys(patch).length && !process.argv.includes('--dry-run')) api(parent, patch);
  if (!valid) throw new Error('Check #1352 for missing or extra tasks and update the reviewed list.');
}
