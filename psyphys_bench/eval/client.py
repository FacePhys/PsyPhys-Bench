"""OpenAI-compatible chat client (vLLM, SGLang and API providers), configured by a model YAML (configs/models/).

payload(messages) turns the internal content list into an OpenAI chat request: images become base64 data URLs
(MIME from the file extension), and the model config's `generation` kwargs (temperature, top_p, top_k,
presence_penalty, max_tokens, chat_template_kwargs, ...) are added at the top level as vLLM expects.
fingerprint(payload) is the sha256 of the canonical request with every image replaced by the sha256 of its bytes,
so it does not depend on where the frames are stored.
`system_prompt: in_user` in the model config (chat templates that reject a system role): the system
text is sent as the first text part of the first user message instead. `system_prefix`: text put before the system
prompt, followed by a blank line (InternVL3.5's thinking mode is switched on by its model card's system prompt).

Response status: ok (finish_reason 'stop' and a non-empty answer) | truncated (finish_reason 'length') |
empty (anything else) | request_error (transport / HTTP error after the configured retries). The answer text is
the message content; reasoning (thinking mode) is kept separately, as returned by the server's reasoning parser.
"""
import base64
import hashlib
import json
import mimetypes
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request as HTTPRequest, urlopen


class OpenAIChat:
    def __init__(self, cfg):
        self.cfg = cfg
        self.endpoints = [e.rstrip('/') for e in cfg['endpoints']]
        self.model = cfg['served_model']
        self.generation = dict(cfg.get('generation') or {})
        self.timeout = cfg.get('timeout_s', 600)
        self.retries = cfg.get('retries', 3)
        self.key = os.environ[cfg['api_key_env']] if cfg.get('api_key_env') else None
        self.system_in_user = cfg.get('system_prompt') == 'in_user'
        self.system_prefix = cfg.get('system_prefix')

    def payload(self, messages):
        """(payload, fingerprint) for internal messages."""
        if self.system_prefix and messages and messages[0]['role'] == 'system':
            messages = [dict(messages[0], content=f"{self.system_prefix}\n\n{messages[0]['content']}"), *messages[1:]]
        if self.system_in_user and messages and messages[0]['role'] == 'system':
            user = messages[1]
            messages = [dict(user, content=[{'type': 'text', 'text': messages[0]['content']}, *user['content']]),
                        *messages[2:]]
        out, canon = [], []
        for m in messages:
            if isinstance(m['content'], str):
                out.append(dict(role=m['role'], content=m['content']))
                canon.append(out[-1])
                continue
            parts, cparts = [], []
            for c in m['content']:
                if c['type'] == 'text':
                    parts.append({'type': 'text', 'text': c['text']})
                    cparts.append(parts[-1])
                else:
                    mime = mimetypes.guess_type(c['path'])[0]
                    if mime not in ('image/jpeg', 'image/png', 'image/webp'):
                        raise ValueError(f'unsupported image type: {c["path"]}')
                    data = Path(c['path']).read_bytes()
                    parts.append({'type': 'image_url', 'image_url': {
                        'url': f'data:{mime};base64,{base64.b64encode(data).decode()}'}})
                    cparts.append({'type': 'image', 'mime': mime, 'sha256': hashlib.sha256(data).hexdigest()})
            out.append(dict(role=m['role'], content=parts))
            canon.append(dict(role=m['role'], content=cparts))
        payload = dict(model=self.model, messages=out, **self.generation)
        canonical = dict(payload, messages=canon)
        digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return payload, digest

    def _headers(self):
        h = {'Content-Type': 'application/json'}
        if self.key:
            h['Authorization'] = 'Bearer ' + self.key
        return h

    def check(self):
        """Every endpoint must serve the configured model (GET /models). Returns the served ids per endpoint."""
        found = {}
        for e in self.endpoints:
            with urlopen(HTTPRequest(e + '/models', headers=self._headers()), timeout=30) as r:
                ids = [m['id'] for m in json.load(r)['data']]
            if self.model not in ids:
                raise RuntimeError(f'{e} serves {ids}, not {self.model}')
            found[e] = ids
        return found

    def send(self, endpoint, payload):
        body = json.dumps(payload).encode()
        started = time.monotonic()
        reply, error = None, None
        for attempt in range(self.retries + 1):
            try:
                req = HTTPRequest(endpoint + '/chat/completions', data=body, headers=self._headers())
                with urlopen(req, timeout=self.timeout) as r:
                    reply = json.load(r)
                reply['choices'][0]
                break
            except HTTPError as exc:
                reply, error = None, f'HTTP {exc.code}: {exc.read()[:300].decode(errors="replace")}'
                if exc.code < 500 and exc.code != 429:   # request rejected (e.g. too many images): not retried
                    break                                # 429 is rate limiting: retried with the backoff below
            except Exception as exc:                     # timeout, connection reset, bad or empty JSON
                reply, error = None, f'{type(exc).__name__}: {exc}'[:300]
            if attempt < self.retries:
                time.sleep(2 ** attempt)
        latency = round(time.monotonic() - started, 3)
        if reply is None:
            return dict(status='request_error', error=error, latency_s=latency, endpoint=endpoint)
        choice = reply['choices'][0]
        message = choice.get('message') or {}
        answer = message.get('content')
        finish = choice.get('finish_reason')
        if finish == 'length':
            status = 'truncated'
        elif finish == 'stop' and isinstance(answer, str) and answer.strip():
            status = 'ok'
        else:
            status = 'empty'
        return dict(status=status, answer=answer, reasoning=message.get('reasoning_content') or message.get('reasoning'),
                    finish_reason=finish, usage=reply.get('usage'), latency_s=latency, endpoint=endpoint, error=None)
