/* Opt in from an embedded app with <script src="/ps-embed-sync.js" defer></script>. */
(() => {
  if (window.parent === window) return
  let role = null, quietUntil = 0, sent = {}, last = null, timer
  const post = (message) => window.parent.postMessage({ psEmbed: true, ...message }, location.origin)
  const fields = () => [...document.querySelectorAll('input[id], textarea[id], select[id]')]
  const snapshot = () => ({
    view: location.hash,
    values: Object.fromEntries(fields().map(field => [field.id, field.value])),
    open: [...document.querySelectorAll('details')].flatMap((item, i) => item.open ? [i] : []),
    scroll: document.scrollingElement?.scrollTop || 0,
    submitted: sent,
  })
  const send = (action = null, delay = 70) => {
    if (role !== 'leader' || Date.now() < quietUntil) return
    clearTimeout(timer)
    timer = setTimeout(() => post({ type: 'state', state: snapshot(), action }), delay)
  }
  const apply = (state, action, initial) => {
    if (!state || typeof state !== 'object') return
    quietUntil = Date.now() + 350
    last = state
    if (typeof state.view === 'string' && state.view !== location.hash) location.hash = state.view
    for (const [id, value] of Object.entries(state.values || {})) {
      const field = document.getElementById(id)
      if (field && typeof value === 'string' && 'value' in field) {
        field.value = value
        field.dispatchEvent(new Event('input', { bubbles: true }))
      }
    }
    const forms = action?.submit ? [action.submit] : initial ? Object.keys(state.submitted || {}) : []
    for (const id of forms) document.getElementById(id)?.requestSubmit?.()
    restore()
  }
  const restore = () => {
    if (!last) return
    document.querySelectorAll('details').forEach((item, i) => { item.open = !!last.open?.includes(i) })
    if (document.scrollingElement) document.scrollingElement.scrollTop = Number(last.scroll) || 0
  }
  new MutationObserver(() => { if (role === 'follower') restore() })
    .observe(document.documentElement, { childList: true, subtree: true })
  for (const event of ['input', 'change', 'click', 'keydown', 'toggle'])
    document.addEventListener(event, () => send(), true)
  document.addEventListener('submit', event => {
    if (!event.target.id) return
    sent = { ...sent, [event.target.id]: true }
    send({ submit: event.target.id }, 0)
  }, true)
  window.addEventListener('hashchange', () => send())
  window.addEventListener('scroll', () => send(null, 100), { passive: true })
  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.source !== window.parent || !event.data?.psEmbed) return
    if (event.data.type === 'role') role = event.data.role
    else if (event.data.type === 'apply') apply(event.data.state, event.data.action, event.data.initial)
  })
  post({ type: 'ready' })
})()
