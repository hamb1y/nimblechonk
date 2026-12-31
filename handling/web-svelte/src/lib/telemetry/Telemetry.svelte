<script lang="ts">
	import { untrack } from 'svelte';
	import { fmt, elapsed, pct, type Metrics } from '../api';
	import Icon from '../Icon.svelte';
	import Resources from './Resources.svelte';
	import Residency from './Residency.svelte';
	import Requests from './Requests.svelte';
	import Throughput from './Throughput.svelte';

	let { metrics: m }: { metrics: Metrics } = $props();
	let generating = $derived(m.state === 'generating'),
		prefilling = $derived(m.state === 'prefilling');
	let label = $derived(
		{
			ready: 'Ready',
			prefilling: 'Prefilling',
			encoding_image: 'Encoding image',
			generating: 'Generating'
		}[m.state]
	);
	// Live chart points: append the engine's live rate on every metrics event
	// while a request is active, so the graphs move in real time instead of
	// only gaining a point when a request completes.
	let decodeLive = $state<number[]>([]);
	let prefillLive = $state<number[]>([]);
	let lastReq = '';
	let lastGenSeen = -1;
	let lastPrefillSeen = -1;
	$effect(() => {
		const st = m.state,
			rid = m.active_req_id,
			gen = m.live.gen_tokens,
			pdone = m.live.prefill_done;
		if (rid && rid !== lastReq) {
			lastReq = rid;
			lastGenSeen = -1;
			lastPrefillSeen = -1;
			untrack(() => {
				decodeLive = [];
				prefillLive = [];
			});
		}
		if (st === 'generating' && gen > lastGenSeen && gen > 0) {
			lastGenSeen = gen;
			const tps = m.live.decode_tps;
			untrack(() => (decodeLive = [...decodeLive.slice(-119), tps]));
		}
		if (st === 'prefilling' && pdone > lastPrefillSeen && pdone > 0) {
			lastPrefillSeen = pdone;
			const tps = m.live.prefill_tps;
			untrack(() => (prefillLive = [...prefillLive.slice(-119), tps]));
		}
	});
	let decodeSeries = $derived(
		generating && decodeLive.length ? [...(m.decode_hist ?? []), ...decodeLive] : (m.decode_hist ?? [])
	);
	let prefillSeries = $derived(
		prefilling && prefillLive.length ? [...(m.prefill_hist ?? []), ...prefillLive] : (m.prefill_hist ?? [])
	);
	let badges = $derived([
		['box', m.model],
		['gpu', m.device],
		['grid', m.gpu_arch],
		['cpu', m.tiers.cpu_kernel],
		['vision', m.vision?.enabled ? m.vision.kernel : 'Vision off']
	] as const);
</script>

<div class="page-head">
	<div class="spread wrap">
		<div class="row title">
			<h1>Telemetry</h1>
			<span class={['badge', m.state === 'ready' ? 'mint' : 'sky']}><i class="dot"></i>{label}</span>
		</div>
		<div class="row summary">
			<span><Icon name="clock" size={15} />Uptime <b class="num">{elapsed(m.uptime_s)}</b></span>
			<span><Icon name="requests" size={15} />Requests <b class="num">{fmt(m.totals.requests)}</b></span>
			<span><Icon name="queue" size={15} />Queued <b class="num">{fmt(m.queued)}</b></span>
		</div>
	</div>
	<div class="hardware row wrap">
		{#each badges as [icon, value]}
			<span class="mono"><Icon name={icon} size={15} />{value || '—'}</span>
		{/each}
	</div>
	{#if m.state !== 'ready'}
		<div class="progress row wrap mono">
			{#if m.active_req_id}<span class="muted">{m.active_req_id}</span>{/if}
			{#if generating}
				{fmt(m.live.gen_tokens)} tokens · {fmt(m.live.decode_tps, 1)} tok/s
			{:else}
				{const done = $derived(prefilling ? m.live.prefill_done : m.vision.live_layer)}
				{const total = $derived(prefilling ? m.live.prefill_total : m.vision.layers)}
				{prefilling ? 'Tokens' : 'CPU ViT layer'}
				{fmt(done)} / {fmt(total)}
				<div class="track sky"><span style:width={pct(done, total) + '%'}></span></div>
				{prefilling ? fmt(m.live.prefill_tps) + ' tok/s' : fmt(pct(done, total)) + '%'}
			{/if}
		</div>
	{/if}
</div>
<div class="stack">
	<div class="pair">
		<Throughput
			kind="Decode"
			history={decodeSeries}
			value={generating ? m.live.decode_tps : (m.last?.decode_tps ?? 0)}
			peak={m.best?.decode_tps ?? 0}
		/>
		<Throughput
			kind="Prefill"
			history={prefillSeries}
			value={prefilling ? m.live.prefill_tps : (m.last?.prefill_tps ?? 0)}
			peak={m.best?.prefill_tps ?? 0}
		/>
		<Resources metrics={m} />
		<Residency metrics={m} />
	</div>
	<Requests requests={m.requests ?? []} />
</div>

<style>
	.title {
		gap: 13px;
	}
	.badge {
		font:
			500 12px Geist,
			sans-serif;
		border-radius: 20px;
		padding: 4px 10px;
		letter-spacing: 0;
	}
	.summary {
		gap: 0;
		font-size: 13px;
		color: var(--muted);
	}
	.summary span,
	.hardware span {
		display: flex;
		align-items: center;
		gap: 7px;
	}
	.summary span + span {
		margin-left: 18px;
		padding-left: 18px;
		border-left: 1px solid #303237;
	}
	.num {
		font-weight: 450;
		color: var(--text);
	}
	.hardware {
		margin-top: 15px;
		gap: 8px;
	}
	.hardware span {
		border: 1px solid var(--line);
		background: #16171a;
		overflow-wrap: anywhere;
		color: var(--secondary);
		border-radius: 6px;
		padding: 5px 9px;
		font-size: 12px;
	}
	.hardware :global(svg) {
		color: var(--muted);
	}
	.progress {
		color: var(--sky);
		margin-top: 16px;
		font-size: 13px;
	}
	.progress .track {
		flex: 1;
		min-width: 80px;
		height: 5px;
	}
	@media (max-width: 900px) {
		.summary span + span {
			margin-left: 10px;
			padding-left: 10px;
		}
	}
	@media (max-width: 740px) {
		.summary {
			font-size: 12px;
			width: 100%;
		}
		.hardware {
			gap: 6px;
			margin-top: 12px;
		}
		.hardware span:nth-child(4) {
			order: -1;
		}
		.hardware span:first-child {
			order: -2;
		}
		.hardware span {
			font-size: 11px;
			padding: 4px 7px;
		}
		.summary span {
			gap: 4px;
		}
	}
	@media (max-width: 450px) {
		.summary :global(svg) {
			display: none;
		}
		.summary {
			font-size: 11px;
		}
		.summary span + span {
			margin-left: 7px;
			padding-left: 7px;
		}
	}
</style>
