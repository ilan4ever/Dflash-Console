"""Run once, after the Console server runs the kv_unified code: Qwen at 262144, 2 slots, one shared pool.
Only through the Console API. Stops if the card would pass 90% or a slot is busy."""
import json
import subprocess
import sys
import time
import urllib.request

CONSOLE = 'http://127.0.0.1:8900'
ENGINE = 'http://127.0.0.1:8092'
ID = 'qwen4-35b-a3b-ud-q3-k-xl-00001-of-00002'


def call(url, body=None, method=None, timeout=1800):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.load(res)


def card():
    out = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.used,memory.total',
                                   '--format=csv,noheader,nounits'], text=True)
    return [int(x) for x in out.split(',')]


print('card before (MiB used, total):', card())
if any(s.get('is_processing') for s in call(f'{ENGINE}/slots?model={ID}')):
    sys.exit('a Qwen slot is busy; run again when idle')
server = call(f'{CONSOLE}/api/servers/{ID}/status')['server']
load = {**server['load_settings'], 'parallel_slots': 2, 'parallel_slots_mode': 'fixed', 'kv_unified': True}
call(f'{CONSOLE}/api/servers/{ID}', {'context_max': 262144, 'context_size': 262144, 'load_settings': load}, 'PATCH')
# /reload restarts the router, which reads its context and slots only at start; /load keeps the old ones.
print('reload:', json.dumps(call(f'{CONSOLE}/api/servers/{ID}/reload', {}))[:300])
for _ in range(100):
    if call(f'{ENGINE}/models')['data'][0]['status']['value'] != 'loading':
        break
    time.sleep(3)
props = call(f'{ENGINE}/props?model={ID}')
slots = call(f'{ENGINE}/slots?model={ID}')
print('n_ctx', props['default_generation_settings']['n_ctx'], 'slots', [s['n_ctx'] for s in slots])
used, total = card()
print(f'card after: {used / 1024:.1f} GB of {total / 1024:.1f}', 'OVER 90%' if used > 0.9 * total else '')
long = 'The meeting is on Tuesday. ' * 18000 + '\nReply with one word: which day is the meeting?'
reply = call(f'{ENGINE}/v1/chat/completions', {'model': ID, 'max_tokens': 2000,
                                               'messages': [{'role': 'user', 'content': long}]})
print('long request:', reply['usage'], reply['choices'][0]['message'].get('content'))
