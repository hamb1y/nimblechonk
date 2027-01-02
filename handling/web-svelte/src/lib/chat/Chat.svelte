<script lang="ts">
	import { onDestroy, tick } from 'svelte';
	import { fmt, pct, json, errorText, type Metrics } from '../api';
	import Icon from '../Icon.svelte';
	import Copy from '../Copy.svelte';
	import Markdown from './Markdown.svelte';
	import {
		imageTypes,
		messages,
		readAttachment,
		streamChat,
		type Attachment,
		type Turn
	} from './stream';

	let { metrics, visible }: { metrics: Metrics | null; visible: boolean } = $props();
	let turns = $state<Turn[]>([]);
	let attachments = $state<Attachment[]>([]);
	let draft = $state(''),
		system = $state(''),
		effort = $state('high');
	let temperature = $state(0.7),
		maxTokens = $state(2048);
	let busy = $state(false),
		reading = $state(0),
		dragging = $state(false),
		settings = $state(false);
	let error = $state(''),
		note = $state(''),
		model = $state('');
	let controller: AbortController;
	let fileInput: HTMLInputElement, input: HTMLTextAreaElement, history: HTMLDivElement;
	let follow = $state(true);
	let canSend = $derived(!busy && !reading && (!!draft.trim() || attachments.length > 0));
	let encoding = $derived(metrics?.state === 'encoding_image');
	let prefilling = $derived(metrics?.state === 'prefilling');
	let vision = $derived(metrics?.vision);
	const efforts = ['low', 'high', 'max'];

	function resize() {
		if (!input) return;
		input.style.height = 'auto';
		input.style.height = Math.min(172, input.scrollHeight) + 'px';
	}
	function updateSetting(event: Event) {
		const target = event.target;
		if (!(target instanceof HTMLInputElement) && !(target instanceof HTMLTextAreaElement)) return;
		if (target.dataset.setting === 'system') {
			system = target.value;
		} else if (target instanceof HTMLInputElement) {
			if (target.dataset.setting === 'temperature') temperature = target.valueAsNumber;
			if (target.dataset.setting === 'maxTokens') maxTokens = target.valueAsNumber;
		}
		syncSettings({ temperature, maxTokens, system });
	}
	function syncSettings(values: { temperature: number; maxTokens: number; system: string }) {
		for (const element of document.querySelectorAll<HTMLElement>('[data-setting]')) {
			if (!(element instanceof HTMLInputElement) && !(element instanceof HTMLTextAreaElement)) continue;
			const value = values[element.dataset.setting as keyof typeof values];
			if (value === undefined) continue;
			const next = typeof value === 'number' && !Number.isFinite(value) ? '' : String(value);
			if (element.value !== next) element.value = next;
		}
		const label = document.querySelector<HTMLElement>('[data-temperature-value]');
		if (label) label.textContent = values.temperature.toFixed(1);
	}
	$effect(() => {
		const last = turns.at(-1);
		if (visible && follow && (last?.text || last?.reasoning || busy || note)) {
			tick().then(() => (history.scrollTop = history.scrollHeight));
		}
	});
	$effect(() => {
		if (visible) tick().then(resize);
	});
	onDestroy(() => controller?.abort());

	async function attach(files: FileList | null) {
		if (!files?.length || busy) return;
		error = '';
		reading++;
		try {
			const added = await Promise.allSettled(Array.from(files, readAttachment));
			for (const item of added) {
				if (item.status === 'fulfilled') attachments.push(item.value);
				else error = errorText(item.reason);
			}
		} finally {
			reading--;
		}
	}
	function paste(event: ClipboardEvent) {
		if (visible && event.clipboardData?.files.length && !busy) {
			event.preventDefault();
			attach(event.clipboardData.files);
		}
	}
	function drag(event: DragEvent) {
		if (!visible || !event.dataTransfer?.types.includes('Files')) return;
		event.preventDefault();
		dragging = !busy;
	}
	function drop(event: DragEvent) {
		if (!visible) return;
		event.preventDefault();
		dragging = false;
		attach(event.dataTransfer?.files ?? null);
	}
	function reset() {
		turns = [];
		attachments = [];
		error = '';
		draft = '';
		note = '';
		follow = true;
		tick().then(() => {
			resize();
			input.focus();
		});
	}
	async function send() {
		if (!canSend) return;
		if (!Number.isInteger(maxTokens) || maxTokens < 1 || (metrics && maxTokens > metrics.ctx_max)) {
			error = 'Choose a valid positive token limit in Settings.';
			settings = true;
			return;
		}
		const user: Turn = { role: 'user', text: draft, images: attachments };
		turns.push(user);
		const history = messages(turns, system);
		turns.push({ role: 'assistant', text: '', reasoning: '' });
		const reply = turns[turns.length - 1];
		attachments = [];
		draft = '';
		error = '';
		busy = true;
		follow = true;
		note = 'Waiting for engine…';
		controller = new AbortController();
		const { signal } = controller;
		tick().then(resize);
		try {
			model =
				metrics?.model ||
				model ||
				(await json<{ data: { id: string }[] }>('/v1/models', undefined, signal)).data[0]?.id;
			if (!model) throw new Error('No model is available.');
			await streamChat(
				{
					model,
					messages: history,
					stream: true,
					stream_options: { include_usage: true },
					reasoning_effort: effort,
					temperature,
					max_tokens: maxTokens
				},
				signal,
				(chunk) => {
					const delta = chunk.choices?.[0]?.delta;
					if (delta?.reasoning_content) reply.reasoning += delta.reasoning_content;
					if (delta?.content) reply.text += delta.content;
					if (chunk.usage) reply.usage = chunk.usage.completion_tokens;
					if (delta?.reasoning_content || delta?.content) note = '';
					if (chunk.choices?.[0]?.finish_reason === 'length') note = 'Token limit reached';
				},
				(comment) => {
					if (comment) note = comment;
				}
			);
			if (!reply.text && !reply.reasoning) throw new Error('No text returned by the engine.');
			if (note !== 'Token limit reached') note = '';
		} catch (e) {
			if (!signal.aborted) error = errorText(e);
			note = '';
			if (!reply.text && !reply.reasoning) {
				turns.splice(-2);
				draft = user.text;
				attachments = user.images ?? [];
			} else reply.interrupted = true;
		} finally {
			busy = false;
			await tick();
			resize();
			if (visible) input.focus();
		}
	}
</script>

<svelte:window
	oninput={updateSetting}
	onpaste={paste}
	ondragover={drag}
	ondrop={drop}
	ondragleave={(e) => {
		if (!e.relatedTarget) dragging = false;
	}}
	ondragend={() => (dragging = false)}
/>
<div class="spread page-head">
	<h1>Chat</h1>
	<div class="row">
		<button class="button mobile" aria-expanded={settings} onclick={() => (settings = !settings)}>
			<Icon name="tune" size={16} />Settings
		</button>
		<button
			class="button"
			onclick={reset}
			disabled={busy || !!reading || !(turns.length || draft || attachments.length || error)}
		>
			<Icon name="plus" size={16} />New chat
		</button>
	</div>
</div>
<div class="playground">
	<section class="panel flush chat">
		<div class="panel-head spread">
			<div class="row mono"><Icon name="box" size={16} />{metrics?.model || model || 'Local model'}</div>
			{#if vision?.enabled}<span class="badge"><Icon name="vision" size={14} />Vision</span>{/if}
		</div>
		<!-- svelte-ignore a11y_no_noninteractive_tabindex (allow keyboard scrolling of the pane) -->
		<div
			class="history scroller"
			bind:this={history}
			onscroll={() => (follow = history.scrollHeight - history.scrollTop - history.clientHeight < 60)}
			role="region"
			aria-label="Conversation"
			tabindex="0"
		>
			{#if !turns.length}
				<div class="welcome">
					<img src="/mark.svg" width="44" alt="" />
					<h2>Start a conversation</h2>
					<p class="muted">Send a message or drop an image to get started.</p>
				</div>
			{/if}
			{#each turns as turn, i}
				{const writing = $derived(busy && i === turns.length - 1)}
				<article>
					<div class="row who">
						{#if turn.role === 'assistant'}<img
								src="/mark.svg"
								width="20"
								alt=""
							/>NimbleChonk{:else}You{/if}
						{#if turn.usage}<small class="muted mono">{fmt(turn.usage)} tokens</small>{/if}
						{#if turn.text && !writing}<Copy text={turn.text} title="Copy message" />{/if}
					</div>
					{#if turn.images?.length}
						<div class="row wrap images">
							{#each turn.images as image}<img src={image.url} alt={image.name} />{/each}
						</div>
					{/if}
					{#if turn.reasoning}
						<details>
							<summary>{writing && !turn.text ? 'Thinking…' : 'Reasoning'}</summary>
							<div class="plain">{turn.reasoning}</div>
						</details>
					{/if}
					{#if turn.role === 'assistant'}<Markdown text={turn.text} />{:else}<div class="plain">
							{turn.text}
						</div>{/if}
					{#if turn.interrupted}<small class="muted">Response interrupted</small>{/if}
				</article>
			{/each}
		</div>
		<div class="composer">
			{#if (encoding && vision) || prefilling}
				{const done = $derived(encoding ? vision!.live_layer : metrics!.live.prefill_done)}
				{const total = $derived(encoding ? vision!.layers : metrics!.live.prefill_total)}
				<div class="progress row mono sky">
					{encoding ? 'CPU ViT layer' : 'Prefilling'}
					{fmt(done)} / {fmt(total)}
					<div class="track"><span style:width={pct(done, total) + '%'}></span></div>
				</div>
			{:else if note}<div class="progress muted mono">{note}</div>{/if}
			{#if error}<div class="feedback rose" role="alert">{error}</div>{/if}
			<div class="compose-box">
				{#if attachments.length || reading}
					<div class="row wrap attachments">
						{#each attachments as image, i}
							<div>
								<img src={image.url} alt={image.name} />
								<button aria-label={'Remove ' + image.name} onclick={() => attachments.splice(i, 1)}>
									<Icon name="close" size={13} />
								</button>
							</div>
						{/each}
						{#if reading}Reading images…{/if}
					</div>
				{/if}
				<textarea
					bind:this={input}
					bind:value={draft}
					rows="2"
					oninput={resize}
					readonly={busy}
					placeholder="Message NimbleChonk…"
					aria-label="Message"
					onkeydown={(e) => {
						if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
							e.preventDefault();
							send();
						}
					}}></textarea>
				<div class="spread">
					<input
						type="file"
						hidden
						multiple
						accept={imageTypes.join(',')}
						bind:this={fileInput}
						onchange={() => {
							attach(fileInput.files);
							fileInput.value = '';
						}}
					/>
					<button
						disabled={busy}
						class="attach"
						onclick={() => fileInput.click()}
						title="Choose PNG, JPEG or WebP images"
					>
						<Icon name="image" />Attach image
					</button>
					{#if busy}
						<button class="button" onclick={() => controller.abort()}>
							<Icon name="stop" size={15} />Stop
						</button>
					{:else}
						<button
							aria-label="Send message"
							title="Send message (Enter)"
							class="primary icon-button"
							disabled={!canSend}
							onclick={send}
						>
							<Icon name="send" />
						</button>
					{/if}
				</div>
			</div>
		</div>
	</section>
	<aside class={['panel', { settings }]}>
		<div class="spread">
			<h2><Icon name="tune" />Settings</h2>
			<button
				class="mobile icon-button ghost"
				aria-label="Close settings"
				onclick={() => (settings = false)}
			>
				<Icon name="close" />
			</button>
		</div>
		<fieldset disabled={busy}>
			<div>
				<h3>Reasoning effort</h3>
				<div class="segments">
					{#each efforts as value}
						<button aria-pressed={effort === value} onclick={() => (effort = value)}>{value}</button>
					{/each}
				</div>
			</div>
			<label>
				<span class="spread">Temperature <span class="mono" data-temperature-value="value">{temperature.toFixed(1)}</span></span>
				<input
					type="range"
					min="0"
					max="2"
					step="0.1"
					data-setting="temperature"
					value={temperature}
				/>
			</label>
			<label>
				Max tokens
				<input
					class="mono"
					type="number"
					min="1"
					max={metrics?.ctx_max}
					step="1"
					data-setting="maxTokens"
					value={maxTokens}
				/>
			</label>
			<label>
				System prompt <span class="muted">(optional)</span>
				<textarea
					rows="5"
					data-setting="system"
					value={system}
					placeholder="Set instructions for the model…"
				></textarea>
			</label>
			<button
				class="button"
				onclick={() => {
					effort = 'high';
					temperature = 0.7;
					maxTokens = 2048;
					system = '';
					syncSettings({ temperature, maxTokens, system });
				}}
			>
				Reset defaults
			</button>
		</fieldset>
	</aside>
</div>
{#if dragging && visible}
	<div class="overlay"><Icon name="image" size={32} />Drop images to attach</div>
{/if}

<style>
	.playground {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(270px, 25%);
		gap: var(--gap);
		position: relative;
	}
	.chat {
		display: flex;
		flex-direction: column;
		height: max(600px, calc(100dvh - var(--header) - 116px));
	}
	.panel-head {
		border-bottom: 1px solid var(--line);
		font-size: 13px;
		color: var(--secondary);
		overflow-wrap: anywhere;
	}
	.history {
		flex: 1;
		min-height: 0;
	}
	.welcome {
		display: flex;
		align-items: center;
		justify-content: center;
		height: 100%;
		flex-direction: column;
		gap: 9px;
		padding: 20px;
		text-align: center;
	}
	.welcome img {
		opacity: 0.78;
		margin-bottom: 10px;
	}
	.welcome h2 {
		font-size: 22px;
		letter-spacing: -0.7px;
	}
	article,
	.composer {
		width: min(100%, 870px);
		margin: auto;
		padding: var(--pad);
	}
	article + article {
		padding-top: 0;
	}
	.who {
		font-weight: 600;
		min-height: 35px;
		margin-bottom: 4px;
	}
	.plain {
		white-space: pre-wrap;
		overflow-wrap: anywhere;
		color: var(--secondary);
		line-height: 1.65;
	}
	.images {
		margin: 8px 0;
	}
	.images img {
		height: 140px;
		max-width: 100%;
		object-fit: contain;
		border-radius: 7px;
	}
	details {
		color: var(--muted);
		font-size: 13px;
		margin: 6px 0 12px;
	}
	details .plain {
		border-left: 2px solid var(--line);
		margin-top: 8px;
		padding-left: 12px;
	}
	.composer {
		padding-top: 10px;
	}
	.progress,
	.feedback {
		margin-bottom: 10px;
		font-size: 12px;
		overflow-wrap: anywhere;
	}
	.progress .track {
		flex: 1;
		height: 5px;
	}
	.compose-box {
		border: 1px solid #3a3c43;
		border-radius: 11px;
		background: var(--raised);
		padding: 12px;
	}
	.compose-box:focus-within {
		border-color: #6c7079;
	}
	.compose-box textarea {
		padding: 3px 4px 8px;
		background: none;
		border: 0;
		min-height: 56px;
		resize: none;
		outline: none;
	}
	.attach {
		color: var(--secondary);
		padding: 6px;
		font-size: 13px;
	}
	.attach:hover {
		color: white;
	}
	.attachments {
		padding: 6px 5px 12px;
		max-height: 150px;
		overflow: auto;
	}
	.attachments div {
		position: relative;
	}
	.attachments img {
		width: 62px;
		height: 62px;
		object-fit: cover;
		border-radius: 6px;
	}
	.attachments button {
		position: absolute;
		background: #26282e;
		border: 1px solid #555;
		right: -5px;
		top: -5px;
		border-radius: 50%;
		padding: 3px;
	}
	.overlay {
		position: fixed;
		inset: 10px;
		display: flex;
		gap: 12px;
		align-items: center;
		justify-content: center;
		pointer-events: none;
		background: #131418ee;
		border: 2px dashed #777;
		border-radius: 12px;
		font-size: 21px;
		z-index: 10;
	}
	aside {
		align-self: start;
	}
	fieldset {
		padding: 0;
		margin: 24px 0 0;
		border: 0;
		display: grid;
		gap: 23px;
		min-width: 0;
	}
	.segments {
		display: flex;
		gap: 3px;
		background: var(--bg);
		border: 1px solid var(--line);
		border-radius: 7px;
		padding: 3px;
		margin-top: 10px;
	}
	.segments button {
		color: var(--muted);
		flex: 1;
		font-size: 13px;
		text-transform: capitalize;
		padding: 6px;
		border-radius: 5px;
	}
	.segments button[aria-pressed='true'] {
		background: #2d2f35;
		color: white;
	}
	label {
		font-weight: 500;
	}
	label input,
	label textarea {
		display: block;
		width: 100%;
		margin: 9px 0 0;
		font-size: 13px;
		accent-color: #e4e6ea;
		font-weight: 400;
	}
	label .muted {
		font-weight: 400;
		font-size: 12px;
	}
	input[type='range'] {
		padding: 0;
	}
	.mobile {
		display: none;
	}
	@media (max-width: 850px) {
		.mobile {
			display: inline-flex;
		}
		.playground {
			grid-template-columns: 100%;
		}
		aside {
			display: none;
			position: absolute;
			right: 0;
			top: 0;
			width: min(100%, 340px);
			box-shadow: 0 12px 45px #000b;
		}
		aside.settings {
			display: block;
		}
		.chat {
			height: max(420px, calc(100dvh - var(--header) - 96px));
		}
		.panel-head {
			font-size: 11px;
		}
		.badge {
			font-size: 10px;
		}
	}
	@media (max-width: 390px) {
		.page-head .button {
			padding: 0 7px;
			gap: 4px;
		}
	}
</style>
