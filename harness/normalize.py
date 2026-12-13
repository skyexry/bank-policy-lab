"""Deterministic argument normalisation for banking_knowledge write calls (component hygiene).

- close_bank_account_7392: drop the optional `reason`, so the tool's default ("Customer requested closure") is stored;
- open_bank_account_4821: strip a trailing "(savings)"/"(checking)" qualifier from `account_class`.

Both apply to direct calls and to calls wrapped in call_discoverable_agent_tool, whose `arguments` may be a JSON
string or a dict. Nothing else is changed. This module has no tau2 dependency so it can be tested on its own.
"""
import json
import re

SUFFIX = re.compile(r'\s*\((savings|checking)\)\s*$', re.I)
WRAPPER = 'call_discoverable_agent_tool'


def normalize_args(tool, args):
    """Return (new_args, list of change descriptions) for one inner tool call; args is never modified."""
    args = dict(args)
    changes = []
    if tool == 'close_bank_account_7392' and 'reason' in args:
        changes.append(f"dropped reason {args.pop('reason')!r}")
    if tool == 'open_bank_account_4821' and isinstance(args.get('account_class'), str):
        fixed = SUFFIX.sub('', args['account_class'])
        if fixed != args['account_class']:
            changes.append(f"account_class {args['account_class']!r} -> {fixed!r}")
            args['account_class'] = fixed
    return args, changes


def normalize_call(name, arguments):
    """Return (new_arguments, changes) for a tool call as the agent emitted it (name, arguments dict)."""
    if name != WRAPPER:
        return normalize_args(name, arguments or {})
    arguments = dict(arguments or {})
    inner = arguments.get('agent_tool_name')
    raw = arguments.get('arguments')
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return arguments, []  # malformed: leave it for the tool to reject, as the baseline would
        if not isinstance(parsed, dict):
            return arguments, []
        new, changes = normalize_args(inner, parsed)
        if changes:
            arguments['arguments'] = json.dumps(new)
    elif isinstance(raw, dict):
        new, changes = normalize_args(inner, raw)
        if changes:
            arguments['arguments'] = new
    else:
        changes = []
    return arguments, [f'{inner}: {c}' for c in changes]


def _selftest():
    cases = [
        (('open_bank_account_4821', {'user_id': 'u', 'account_type': 'savings', 'account_class': 'Green Account (savings)'}),
         {'user_id': 'u', 'account_type': 'savings', 'account_class': 'Green Account'}, 1),
        (('open_bank_account_4821', {'account_class': 'Green Account (Checking) '}), {'account_class': 'Green Account'}, 1),
        (('open_bank_account_4821', {'account_class': 'Green Account'}), {'account_class': 'Green Account'}, 0),
        (('open_bank_account_4821', {'account_class': 'Green (savings) Account'}), {'account_class': 'Green (savings) Account'}, 0),
        (('close_bank_account_7392', {'account_id': 'a', 'reason': 'Moving to Evergreen'}), {'account_id': 'a'}, 1),
        (('close_bank_account_7392', {'account_id': 'a'}), {'account_id': 'a'}, 0),
        (('transfer_to_human_agents', {'summary': 's', 'reason': 'fraud_or_security_concern'}),
         {'summary': 's', 'reason': 'fraud_or_security_concern'}, 0),
        ((WRAPPER, {'agent_tool_name': 'open_bank_account_4821', 'arguments': '{"account_class": "Gold Account (savings)"}'}),
         {'agent_tool_name': 'open_bank_account_4821', 'arguments': '{"account_class": "Gold Account"}'}, 1),
        ((WRAPPER, {'agent_tool_name': 'close_bank_account_7392', 'arguments': {'account_id': 'a', 'reason': 'x'}}),
         {'agent_tool_name': 'close_bank_account_7392', 'arguments': {'account_id': 'a'}}, 1),
        ((WRAPPER, {'agent_tool_name': 'close_bank_account_7392', 'arguments': 'not json'}),
         {'agent_tool_name': 'close_bank_account_7392', 'arguments': 'not json'}, 0),
        ((WRAPPER, {'agent_tool_name': 'get_all_user_accounts_by_user_id_3847', 'arguments': '{"user_id": "u"}'}),
         {'agent_tool_name': 'get_all_user_accounts_by_user_id_3847', 'arguments': '{"user_id": "u"}'}, 0),
    ]
    for (name, args), want, n in cases:
        before = json.dumps(args, sort_keys=True)
        got, changes = normalize_call(name, args)
        assert got == want and len(changes) == n, (name, args, got, changes)
        assert json.dumps(args, sort_keys=True) == before, 'input was modified'
    print(f'normalize selftest: {len(cases)} cases passed')


if __name__ == '__main__':
    _selftest()
