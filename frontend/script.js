const { createApp } = Vue

createApp({
    data() {
        return {
            tab: 'chat',
            sessionId: 'session_' + Date.now(),
            sessions: [],
            showSessions: false,
            messages: [],
            input: '',
            loading: false,
            abort: null,
            autoScroll: true,
            selectedFile: null,
            uploading: false,
            steps: [],
            jobId: '',
            pollTimer: null,
            docs: [],
            deleteJobs: {},
            deleteTimers: {},
        }
    },
    methods: {
        // ==== 聊天 ====
        md(text) { return marked.parse(text || '') },
        escape(text) {
            const d = document.createElement('div')
            d.textContent = text
            return d.innerHTML
        },
        resize() {
            const ta = this.$refs.ta
            ta.style.height = 'auto'
            ta.style.height = ta.scrollHeight + 'px'
        },
        onKey(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                this.send()
            }
        },
        stop() { this.abort?.abort() },
        openImage(url) {
            window.open(url, '_blank')
        },
        checkScroll() {
            const el = this.$refs.chatArea
            if (!el) return
            const threshold = 100
            this.autoScroll = (el.scrollHeight - el.scrollTop - el.clientHeight) < threshold
        },
        scrollDown() {
            if (!this.autoScroll) return
            this.$nextTick(() => {
                const el = this.$refs.chatArea
                if (el) el.scrollTop = el.scrollHeight
            })
        },
        async send() {
            const text = this.input.trim()
            if (!text || this.loading) return
            this.messages.push({ text, isUser: true })
            this.input = ''
            this.resize()
            this.loading = true
            this.autoScroll = true
            this.messages.push({ text: '', isUser: false, isThinking: true, ragSteps: [], sources: [], isMultimodalLoading: false })
            const idx = this.messages.length - 1
            this.scrollDown()

            this.abort = new AbortController()
            try {
                const res = await fetch('/chat/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text, session_id: this.sessionId }),
                    signal: this.abort.signal,
                })
                if (!res.ok) throw new Error(`HTTP ${res.status}`)
                const reader = res.body.getReader()
                const dec = new TextDecoder()
                let buf = ''
                while (true) {
                    const { done, value } = await reader.read()
                    if (done) break
                    buf += dec.decode(value, { stream: true })
                    let i
                    while ((i = buf.indexOf('\n\n')) !== -1) {
                        const sse = buf.slice(0, i)
                        buf = buf.slice(i + 2)
                        if (!sse.startsWith('data: ')) continue
                        const raw = sse.slice(6)
                        if (raw === '[DONE]') continue
                        try {
                            const d = JSON.parse(raw)
                            if (d.type === 'content') {
                                this.messages[idx].isThinking = false
                                this.messages[idx].isMultimodalLoading = false
                                this.messages[idx].text += d.content
                            } else if (d.type === 'rag_step') {
                                this.messages[idx].ragSteps.push(d.step)
                                console.log('[rag_step]', d.step)
                                if (d.step.label && d.step.label.includes('多模态')) {
                                    this.messages[idx].isMultimodalLoading = true
                                }
                                if (d.step.sources) {
                                    // 计算相对分数（相对于最高分）
                                    const sources = d.step.sources
                                    const maxScore = Math.max(...sources.map(s => s.score || 0))
                                    sources.forEach(s => {
                                        s.relativeScore = maxScore > 0 ? Math.round((s.score / maxScore) * 100) : 0
                                    })
                                    this.messages[idx].sources = sources
                                }
                                if (d.step.confidence) {
                                    this.messages[idx].confidence = d.step.confidence
                                    this.messages[idx].confidenceLabel = d.step.confidence_label
                                }
                            } else if (d.type === 'error') {
                                this.messages[idx].isThinking = false
                                this.messages[idx].text = `错误: ${d.content}`
                            }
                        } catch (_) { }
                    }
                    this.scrollDown()
                }
            } catch (e) {
                if (e.name === 'AbortError') {
                    this.messages[idx].isThinking = false
                    this.messages[idx].text = this.messages[idx].text || '(已停止)'
                } else {
                    this.messages[idx].isThinking = false
                    this.messages[idx].text = `出错了: ${e.message}`
                }
            } finally {
                this.loading = false
                this.abort = null
                this.scrollDown()
            }
        },

        // ==== 会话 ====
        newSession() {
            this.sessionId = 'session_' + Date.now()
            this.messages = []
            this.showSessions = false
        },
        async loadSessions() {
            try {
                const r = await fetch('/sessions')
                if (r.ok) {
                    const d = await r.json()
                    this.sessions = d.sessions || []
                }
            } catch (_) { }
        },
        async openSession(id) {
            this.sessionId = id
            this.showSessions = false
            try {
                const r = await fetch(`/sessions/${id}`)
                if (r.ok) {
                    const d = await r.json()
                    this.messages = (d.messages || []).map(m => ({
                        text: m.content,
                        isUser: m.type === 'human',
                    }))
                }
            } catch (_) { }
        },
        async deleteSession(id) {
            if (!confirm('确定删除此会话？')) return
            try {
                await fetch(`/sessions/${id}`, { method: 'DELETE' })
                this.sessions = this.sessions.filter(s => s.session_id !== id)
                if (this.sessionId === id) this.newSession()
            } catch (e) { alert('删除失败: ' + e.message) }
        },

        // ==== 文档 ====
        icon(t) {
            return t === 'PDF' ? '📕' : t === 'Word' ? '📘' : t === 'Excel' ? '📊' : '📄'
        },
        onFile(e) {
            this.selectedFile = e.target.files[0] || null
            this.steps = []
            this.stopPoll()
        },
        stopPoll() {
            if (this.pollTimer) { clearInterval(this.pollTimer); this.pollTimer = null }
        },
        async upload() {
            if (!this.selectedFile || this.uploading) return
            this.uploading = true
            this.stopPoll()

            try {
                const form = new FormData()
                form.append('file', this.selectedFile)
                const xhr = new XMLHttpRequest()
                xhr.open('POST', '/documents/upload/async')
                xhr.upload.onprogress = (e) => {
                    if (!e.lengthComputable) return
                    const pct = Math.round(e.loaded / e.total * 100)
                    const s = this.steps.find(s => s.key === 'upload')
                    if (s) { s.percent = pct; s.status = 'running'; s.message = `已上传 ${pct}%` }
                }
                const data = await new Promise((resolve, reject) => {
                    xhr.onload = () => {
                        if (xhr.status >= 200 && xhr.status < 300) {
                            try { resolve(JSON.parse(xhr.responseText)) } catch { reject(new Error('解析失败')) }
                        } else {
                            try { const e = JSON.parse(xhr.responseText); reject(new Error(e.detail || `HTTP ${xhr.status}`)) }
                            catch { reject(new Error(`HTTP ${xhr.status}`)) }
                        }
                    }
                    xhr.onerror = () => reject(new Error('上传失败'))
                    xhr.onabort = () => reject(new Error('已取消'))
                    xhr.send(form)
                })

                this.steps = [
                    { key: 'upload', label: '文档上传', percent: 100, status: 'completed', message: '上传完成' },
                    { key: 'cleanup', label: '清理旧版本', percent: 0, status: 'pending', message: '' },
                    { key: 'parse', label: '解析与分块', percent: 0, status: 'pending', message: '' },
                    { key: 'parent_store', label: '父块入库', percent: 0, status: 'pending', message: '' },
                    { key: 'vector_store', label: '向量化入库', percent: 0, status: 'pending', message: '' },
                ]
                this.jobId = data?.job_id || ''

                if (this.jobId) {
                    const poll = async () => {
                        try {
                            const r = await fetch(`/documents/upload/jobs/${this.jobId}`)
                            if (!r.ok) return
                            const job = await r.json()
                            if (Array.isArray(job.steps)) {
                                this.steps = job.steps.map(s => ({
                                    key: s.key, label: s.label,
                                    percent: s.percent, status: s.status, message: s.message || '',
                                }))
                            }
                            if (job.status === 'completed') {
                                this.stopPoll()
                                this.uploading = false
                                this.selectedFile = null
                                if (this.$refs.fileInput) this.$refs.fileInput.value = ''
                                this.loadDocs()
                            } else if (job.status === 'failed') {
                                this.stopPoll()
                                this.uploading = false
                            }
                        } catch (_) { }
                    }
                    poll()
                    this.pollTimer = setInterval(poll, 1000)
                } else {
                    this.uploading = false
                }
            } catch (e) {
                const s = this.steps.find(s => s.key === 'upload')
                if (s) { s.status = 'failed'; s.message = e.message }
                this.uploading = false
            }
        },
        async loadDocs() {
            try {
                const r = await fetch('/documents')
                if (r.ok) {
                    const data = await r.json()
                    this.docs = data.documents || []
                }
            } catch (_) { }
        },
        async deleteDoc(filename) {
            if (!confirm(`确定删除 "${filename}"？`)) return

            // 记录删除状态
            this.deleteJobs[filename] = { status: 'running', message: '正在提交...' }
            try {
                const r = await fetch(`/documents/delete/async/${encodeURIComponent(filename)}`, { method: 'DELETE' })
                if (!r.ok) {
                    const e = await r.json().catch(() => ({}))
                    throw new Error(e.detail || `HTTP ${r.status}`)
                }
                const data = await r.json()
                this.deleteJobs[filename] = { jobId: data.job_id, status: 'running', message: data.message }

                // 轮询删除进度
                const poll = async () => {
                    try {
                        const r = await fetch(`/documents/delete/jobs/${data.job_id}`)
                        if (!r.ok) return
                        const job = await r.json()
                        this.deleteJobs[filename] = {
                            jobId: data.job_id,
                            status: job.status,
                            message: job.message || '',
                            steps: job.steps || [],
                        }
                        if (job.status === 'completed') {
                            clearInterval(this.deleteTimers[filename])
                            // 3 秒后从列表移除
                            setTimeout(() => {
                                this.docs = this.docs.filter(d => d.filename !== filename)
                                delete this.deleteJobs[filename]
                            }, 3000)
                        } else if (job.status === 'failed') {
                            clearInterval(this.deleteTimers[filename])
                        }
                    } catch (_) { }
                }
                poll()
                this.deleteTimers[filename] = setInterval(poll, 1000)
            } catch (e) {
                this.deleteJobs[filename] = { status: 'failed', message: e.message }
            }
        },
    },
    watch: {
        tab(v) { if (v === 'docs') this.loadDocs() },
    },
    async mounted() {
        await this.loadSessions()
        if (this.sessions.length) {
            this.sessionId = this.sessions[0].session_id
            await this.openSession(this.sessionId)
        }
    },
    beforeUnmount() {
        this.stopPoll()
        Object.values(this.deleteTimers).forEach(t => clearInterval(t))
    },
}).mount('#app')
