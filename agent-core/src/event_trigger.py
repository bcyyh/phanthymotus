"""Canvas rules for single-field JSON streams and explicit execution targets."""

from __future__ import annotations

import asyncio
import json
import math
import operator
import re
import time
from dataclasses import dataclass, field
from uuid import uuid4

NAME = 'event_trigger'
FORMAT = 'data/json'
_COMPARISONS = {'lt': operator.lt, 'gt': operator.gt, 'eq': operator.eq}
_FIELDS = {
    'field': {'type': 'string', 'title': '监测字段', 'description': '填数据里的字段名，嵌套字段用点分隔，例如 soc 或 status.ready。'},
    'operator': {'type': 'string', 'title': '判断条件', 'oneOf': [
        {'const': 'lt', 'title': '低于'}, {'const': 'gt', 'title': '高于'}, {'const': 'eq', 'title': '等于'},
    ], 'default': 'lt'},
    'value': {'type': 'string', 'title': '比较值', 'description': '数字如 20，布尔值如 false，文本如 "fault"。'},
    'hold_s': {'type': 'number', 'title': '持续秒数（0 为立即）', 'default': 0, 'minimum': 0},
    'max_gap_s': {'type': 'number', 'title': '数据断流判定（秒）', 'default': 3, 'minimum': 0.1, 'advanced': True},
    'target': {'type': 'string', 'title': '触发后执行', 'format': 'event-trigger-target'},
    'arguments': {'type': 'object', 'title': '动作参数或 Skill 输入', 'default': {},
                  'description': '例如 {"text":"机器人电量不足"} 或 {"station":"装配台 A"}。'},
    'enabled': {'type': 'boolean', 'title': '启用自动执行', 'default': False,
                'description': '关闭时仍可看数据和预览条件。'},
}
TOOL = {
    'name': NAME, 'type': 'processor', 'multiInstance': True,
    'description': '订阅一路 JSON 数据，条件满足后执行已绑定的 Card 动作或已启用的 Skill。',
    'topic_in': [{'format': FORMAT}],
    'inputSchema': {'type': 'object', 'properties': {
        'action': {'type': 'string', 'enum': ['preview', 'start', 'stop', 'info', 'config'],
                   'default': 'preview'},
        'sample': {'type': 'string', 'description': '预览用 JSON 对象，留空查看最近读数。预览不会执行目标。'},
    }, 'x-action-params': {'preview': {'params': ['sample'], 'description': '查看规则状态或用一条样本预览。'}}},
    'configSchema': {'type': 'object',
                     'properties': {key: {**value, 'scope': 'instance'} for key, value in _FIELDS.items()},
                     'required': ['field', 'operator', 'value']},
}


def _scalar(value):
    return (isinstance(value, (bool, str)) or
            type(value) is int or (type(value) is float and math.isfinite(value)))


def _numeric(value):
    return type(value) in (int, float) and _scalar(value)


@dataclass(frozen=True)
class Rule:
    path: tuple[str, ...]
    op: str
    threshold: int | float | bool | str
    hold: float
    max_gap: float

    @classmethod
    def from_config(cls, cfg):
        field_name = cfg.get('field', '')
        path = tuple(field_name.strip().split('.')) if isinstance(field_name, str) else ()
        op = cfg.get('operator', 'lt')
        threshold = json.loads(cfg.get('value', ''))
        hold, max_gap = (cfg.get('hold_s', 0), cfg.get('max_gap_s', 3))
        if not path or not all(path) or not isinstance(op, str) or op not in _COMPARISONS:
            raise ValueError('需要监测字段和有效的判断条件。')
        if not _scalar(threshold) or (op != 'eq' and not _numeric(threshold)):
            raise ValueError('高于/低于只接受数值，等于接受数值、布尔值或字符串。')
        if not _numeric(hold) or hold < 0 or not _numeric(max_gap) or max_gap < 0.1:
            raise ValueError('持续秒数须大于等于 0，断流判定须至少 0.1 秒。')
        return cls(path, op, threshold, hold, max_gap)

    def evaluate(self, sample):
        value = sample
        for key in self.path:
            value = value.get(key) if isinstance(value, dict) else None
        if not _scalar(value):
            return None, None
        numeric = _numeric(self.threshold)
        if (_numeric(value) if numeric else type(value) is type(self.threshold)):
            return value, _COMPARISONS[self.op](value, self.threshold)
        return value, None


@dataclass
class Observation:
    rule: Rule
    value: object = None
    matches: bool | None = None
    last_received: float | None = None
    since: float | None = None
    latched: bool = False

    def observe(self, sample, now):
        if self.last_received is not None and now - self.last_received >= self.rule.max_gap:
            self.since = None
        self.last_received = now
        self.value, self.matches = self.rule.evaluate(sample)
        if self.matches is not True:
            self.since = None
            if self.matches is False:
                self.latched = False
            return False
        if self.since is None:
            self.since = now
        if self.latched or now - self.since < self.rule.hold:
            return False
        self.latched = True
        return True

    def status(self, now):
        age = None if self.last_received is None else now - self.last_received
        fresh = age is not None and age < self.rule.max_gap
        state = ('waiting' if age is None else 'stale' if not fresh else
                 'unknown' if self.matches is None else 'normal' if not self.matches else
                 'matched' if self.latched else 'timing')
        return {'state': state, 'value': self.value, 'matches': self.matches if fresh else None,
                'input_age_s': round(age, 2) if age is not None else None,
                'held_s': round(now - self.since, 2) if fresh and self.since is not None else 0}


def _card_actions():
    """Resolve canvas instance and action together. The target list is also the dispatch allowlist."""
    import config
    import mcp_client

    layout = config.main.get('canvas_layout') or {}
    cards = {card['id']: card for card in layout.get('cards', [])}
    core_ids = {key for key, card in cards.items()
                if card.get('mcpId') == 'agentcore' and card.get('toolName') == 'decision_core'}
    for binding in layout.get('execConnections', []):
        card_id = binding.get('toCardId')
        card = cards.get(card_id, {})
        mcp_id, name = card.get('mcpId'), card.get('toolName')
        if (binding.get('fromCardId') not in core_ids or mcp_id != binding.get('toMcpId')
                or name != binding.get('toToolName') or mcp_id in ('agentcore', 'channel')
                or not mcp_id or mcp_id.startswith('peer:')):
            continue
        entry = mcp_client.registry.get(mcp_id, {})
        if not entry.get('online'):
            continue
        root = f'mcp__{mcp_id}__{name}'
        for full_name in entry.get('tool_groups', {}).get(name) or [root]:
            schema = entry.get('schemas', {}).get(full_name)
            if not schema:
                continue
            split_action = entry.get('split_map', {}).get(full_name, {}).get('action')
            public = mcp_client.present_to_llm(
                schema, entry.get('tool_meta', {}).get(full_name), split_action=split_action)
            if public is None:
                continue
            if split_action:
                actions = [split_action]
            else:
                prop = public.get('parameters', {}).get('properties', {}).get('action', {})
                actions = prop.get('enum') if prop else ['']
            for action in actions or []:
                if action in ('start', 'stop', 'config', 'cancel', 'interrupt'):
                    continue
                yield {'id': json.dumps([card_id, full_name, action], separators=(',', ':')),
                       'label': f'{card.get("driverName") or mcp_id} · {name}' + (f'.{action}' if action else ''),
                       'kind': 'action', 'tool': name, 'mcp_id': mcp_id, 'name': full_name,
                       'instance_id': card_id, 'action': action, 'split': bool(split_action), 'schema': public}


def _skill_actions(skill, actions):
    required = skill.get('requiredTools')
    if not isinstance(required, list) or not required or not all(isinstance(t, str) for t in required):
        return {}
    selected = {}
    for tool in required:
        choices = [a for a in actions
                   if tool in (a['tool'], a['name'], f"{a['tool']}__{a['action']}")]
        if len({a['instance_id'] for a in choices}) != 1:
            return {}
        for action in choices:
            selected[action['id']] = action
    by_name = {}
    for action in selected.values():
        by_name.setdefault(action['name'], []).append(action)
    return by_name


def targets():
    from event.skills import visible_skills

    actions = list({a['id']: a for a in _card_actions()}.values())
    choices = {a['id']: a for a in actions}
    for skill in visible_skills():
        if skill.get('attachment') or skill.get('files') or not skill.get('instruction'):
            continue
        allowed = _skill_actions(skill, actions)
        if allowed:
            key = f"skill:{skill['slug']}"
            choices[key] = {'id': key, 'kind': 'skill', 'label': skill.get('name') or skill['slug'],
                            'instruction': skill['instruction'], 'allowed': allowed}
    return choices


def tool_arguments(target, supplied):
    from jsonschema import validate

    if not isinstance(supplied, dict):
        raise ValueError('执行参数必须是 JSON 对象。')
    if supplied.keys() & {'instance_id', 'input_topic', 'input_topics', 'concurrent', 'action'}:
        raise ValueError('执行参数不可覆盖动作、实例或连线。')
    args = dict(supplied)
    if target['action'] and not target['split']:
        args['action'] = target['action']
    schema = target['schema']['parameters']
    validate(args, schema)
    extra = args.keys() - schema.get('properties', {}).keys()
    if extra:
        raise ValueError(f'动作参数未声明：{", ".join(sorted(extra))}。')
    return {**args, 'instance_id': target['instance_id']}


@dataclass
class Instance:
    observation: Observation
    topic: str
    target: str
    arguments: dict
    enabled: bool
    last_run: dict = field(default_factory=dict)
    cancel_event: asyncio.Event | None = None


@dataclass
class Run:
    instance_id: str
    instance: Instance
    evidence: dict
    matched_since: float


_instances: dict[str, Instance] = {}


def is_current(run):
    from collector import project_running

    return project_running() and _instances.get(run.instance_id) is run.instance


def is_dispatchable(run):
    observation = run.instance.observation
    return (is_current(run) and observation.since == run.matched_since
            and observation.status(time.monotonic())['state'] == 'matched')


async def report(run, status, **details):
    from api.motus_stream import push_event

    payload = {**run.evidence, 'status': status, **details}
    run.instance.last_run = payload
    await push_event({'type': 'event_trigger', 'mcp_id': 'agentcore', 'payload': payload})


async def _receive(instance_id, instance, data, fmt):
    import collector

    if _instances.get(instance_id) is not instance:
        return
    try:
        sample = json.loads(data) if fmt == FORMAT else None
    except (ValueError, UnicodeError):
        sample = None
    if instance.enabled and not collector.project_running():
        instance.observation.since = None
        return
    now = time.monotonic()
    if not instance.observation.observe(sample, now) or not instance.enabled:
        return
    if instance.last_run.get('status') in ('queued', 'running'):
        return
    state = instance.observation.status(now)
    rule = instance.observation.rule
    run = Run(instance_id, instance, {
        'event_id': uuid4().hex, 'card_id': instance_id, 'topic': instance.topic,
        'field': '.'.join(rule.path), 'value': state['value'], 'operator': rule.op,
        'threshold': rule.threshold, 'held_s': state['held_s'], 'ts': time.time(),
    }, instance.observation.since)
    instance.last_run = {**run.evidence, 'status': 'queued'}
    accepted = collector.submit_card_trigger(run)
    await report(run, 'queued' if accepted else 'failed', **({} if accepted else {'message': '事件队列已满。'}))


def stop(instance_id):
    import ros2_bridge

    instance = _instances.pop(instance_id, None)
    if instance is not None:
        if instance.cancel_event is not None:
            instance.cancel_event.set()
        ros2_bridge.unsubscribe(f'{NAME}:{instance_id}')


async def handle(args):
    from api.canvas import tool_config_key
    import config
    from jsonschema import ValidationError
    import ros2_bridge

    action = args.get('action', 'preview')
    instance_id = args.get('instance_id', '')
    if action == 'targets':
        return {'targets': [{k: a[k] for k in ('id', 'label', 'kind')} for a in targets().values()]}
    if not isinstance(instance_id, str) or not instance_id:
        return {'state': 'idle'} if action in ('info', 'stop') else {'state': 'error', 'message': '缺少卡片实例。'}
    cfg = config.main.get(tool_config_key('agentcore', NAME, instance_id)) or {}
    instance = _instances.get(instance_id)
    if action == 'config':
        # The canvas has already persisted per-instance config. Apply on project start.
        return {'state': 'configured'}
    if action == 'stop':
        stop(instance_id)
        return {'state': 'idle'}
    if action == 'info' or (action == 'preview' and not args.get('sample')):
        if not instance:
            return {'state': 'idle', 'message': '启动智能控制后显示实时读数。'}
        return {**instance.observation.status(time.monotonic()), 'enabled': instance.enabled,
                'topic_in': [{'topic': instance.topic, 'format': FORMAT}], 'last_run': instance.last_run}
    try:
        if not isinstance(cfg, dict):
            raise ValueError('卡片配置必须是 JSON 对象。')
        rule = Rule.from_config(cfg)
        if action == 'preview':
            sample = json.loads(args['sample'])
            if not isinstance(sample, dict):
                raise ValueError('预览样本必须是 JSON 对象。')
            value, matches = rule.evaluate(sample)
            return {'state': 'preview', 'value': value, 'matches': matches, 'hold_s': rule.hold,
                    'execution_requested': False}
        if action != 'start':
            raise ValueError('不支持此操作。')
        topic = args.get('input_topic', '')
        if not isinstance(topic, str) or not re.fullmatch(r'(/[A-Za-z_][A-Za-z_0-9]*)+', topic):
            raise ValueError('请连接一路 JSON 数据输出。')
        if len(args.get('input_topics') or []) > 1:
            raise ValueError('一张事件触发卡只接受一路输入。')
        enabled = cfg.get('enabled') is True
        selected = cfg.get('target') or ''
        arguments = cfg.get('arguments', {})
        if enabled:
            target = targets().get(selected)
            if not target:
                raise ValueError('执行目标不可用，请检查执行线或已启用的 Skill。')
            if target['kind'] == 'action':
                tool_arguments(target, arguments)
            elif not isinstance(arguments, dict):
                raise ValueError('Skill 输入必须是 JSON 对象。')
        stop(instance_id)
        instance = Instance(Observation(rule), topic, selected, arguments, enabled)

        async def receive(data, fmt):
            await _receive(instance_id, instance, data, fmt)

        if not ros2_bridge.subscribe(f'{NAME}:{instance_id}', topic, FORMAT, asyncio.get_running_loop(), receive):
            raise ValueError('ROS2 数据桥不可用。')
        _instances[instance_id] = instance
        return {'state': 'running', 'topic_in': [{'topic': topic, 'format': FORMAT}]}
    except (ValueError, TypeError, ValidationError) as error:
        return {'state': 'error', 'message': error.message if isinstance(error, ValidationError) else str(error)}
