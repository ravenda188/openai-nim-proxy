// server.js - OpenAI to NVIDIA NIM API Proxy (with Groq failover)
const express = require('express');
const cors = require('cors');
const axios = require('axios');

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json({ limit: '128mb' }));

// NVIDIA NIM API configuration (primary provider)
const NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
const NIM_API_KEY = process.env.NIM_API_KEY;

// Groq API configuration (automatic fallback on NIM 429/502/503/504/timeout)
const GROQ_API_BASE = process.env.GROQ_API_BASE || 'https://api.groq.com/openai/v1';
const GROQ_API_KEY = process.env.GROQ_API_KEY;
const GROQ_FALLBACK_MODEL = process.env.GROQ_FALLBACK_MODEL || 'openai/gpt-oss-120b';

// 🔥 REASONING DISPLAY TOGGLE
const SHOW_REASONING = false;

// Default max tokens (32K — change to 32 if you literally want a 32-token cap)
const DEFAULT_MAX_TOKENS = 32000;
const GROQ_MAX_TOKENS = 8192;
const MODEL_MAX_TOKENS = {};

// Model mapping (adjust based on available NIM models)
const MODEL_MAPPING = {
  'nemotron-3-ultra-550b-a55b': 'nvidia/nemotron-3-ultra-550b-a55b',
  'nemotron-3.5-super-vl-120b-a12b': 'nvidia/nemotron-3.5-super-vl-120b-a12b',
  'kimi-k3.1-pro': 'moonshotai/kimi-k3.1-pro',
  'minimax-m3.1-flash': 'minimaxai/minimax-m3.1-flash',
  'step-5-preview': 'stepfun-ai/step-5-preview',
  'glm-5.3-flash': 'z-ai/glm-5.3-flash'
};

const THINKING_MODELS = new Set([]);
const RETRYABLE_STATUSES = new Set([429, 502, 503, 504]);

function isRetryableError(err) {
  const status = err.response?.status;
  return (
    RETRYABLE_STATUSES.has(status) ||
    err.code === 'ECONNABORTED' ||
    err.code === 'ETIMEDOUT' ||
    err.code === 'ECONNRESET'
  );
}

// Retry helper for 429 / 502 / 503 / 504 / network timeouts on NIM requests
async function postWithRetry(url, data, config, maxRetries = 3) {
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await axios.post(url, data, config);
    } catch (err) {
      const status = err.response?.status || err.code;
      if (status === 429) {
        const headers = err.response?.headers || {};
        console.log('[429 HEADERS]', {
          'retry-after': headers['retry-after'],
          'x-ratelimit-limit': headers['x-ratelimit-limit'],
          'x-ratelimit-remaining': headers['x-ratelimit-remaining'],
          'x-ratelimit-reset': headers['x-ratelimit-reset']
        });
      }

      if (isRetryableError(err) && attempt < maxRetries) {
        const waitMs = 2000 * (attempt + 1);
        console.log(`[RETRY] Got ${status}, retrying in ${waitMs}ms (attempt ${attempt + 1}/${maxRetries})`);
        await new Promise(resolve => setTimeout(resolve, waitMs));
        continue;
      }
      throw err;
    }
  }
}

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'OpenAI to NVIDIA NIM Proxy (with Groq failover)',
    reasoning_display: SHOW_REASONING,
    default_max_tokens: DEFAULT_MAX_TOKENS,
    thinking_models: Array.from(THINKING_MODELS),
    groq_fallback_enabled: !!GROQ_API_KEY,
    groq_fallback_model: GROQ_API_KEY ? GROQ_FALLBACK_MODEL : null
  });
});

// List models endpoint (OpenAI compatible)
app.get('/v1/models', (req, res) => {
  const nimModels = Object.keys(MODEL_MAPPING).map(model => ({
    id: model,
    object: 'model',
    created: Math.floor(Date.now() / 1000),
    owned_by: 'nvidia-nim-proxy'
  }));

  res.json({
    object: 'list',
    data: nimModels
  });
});

// Chat completions endpoint (main proxy)
app.post('/v1/chat/completions', async (req, res) => {
  try {
    const { model, messages, temperature, max_tokens, stream } = req.body;
    const safeTemp = temperature ?? 0.75;
    const isStream = Boolean(stream);

    console.log(`[REQUEST] model=${model} requested_max_tokens=${max_tokens} temperature=${safeTemp} stream=${isStream}`);

    // Resolve NVIDIA NIM model
    let nimModel = MODEL_MAPPING[model];
    if (!nimModel) {
      const modelLower = (model || '').toLowerCase();
      if (modelLower.includes('gpt-4') || modelLower.includes('claude-opus') || modelLower.includes('405b')) {
        nimModel = 'meta/llama-3.1-405b-instruct';
      } else if (modelLower.includes('claude') || modelLower.includes('gemini') || modelLower.includes('70b')) {
        nimModel = 'meta/llama-3.1-70b-instruct';
      } else {
        nimModel = 'meta/llama-3.1-8b-instruct';
      }
    }

    const needsThinking = THINKING_MODELS.has(nimModel);

    const nimRequest = {
      model: nimModel,
      messages,
      temperature: safeTemp,
      max_tokens: max_tokens ?? MODEL_MAX_TOKENS[nimModel] ?? DEFAULT_MAX_TOKENS,
      chat_template_kwargs: needsThinking ? { thinking: true, enable_thinking: true } : undefined,
      stream: isStream
    };

    try {
      const response = await postWithRetry(`${NIM_API_BASE}/chat/completions`, nimRequest, {
        headers: {
          'Authorization': `Bearer ${NIM_API_KEY}`,
          'Content-Type': 'application/json'
        },
        responseType: isStream ? 'stream' : 'json',
        timeout: 600000
      });

      console.log(`[PROVIDER USED] nim (${nimModel})`);
      return handleProviderResponse(response, model, isStream, res);
    } catch (nimError) {
      // Automatic failover to Groq if configured and NIM failed with a retryable error
      if (GROQ_API_KEY && isRetryableError(nimError)) {
        const reason = nimError.response?.status || nimError.code || nimError.message;
        console.warn(`[FAILOVER] NIM failed (${reason}); routing to Groq (${GROQ_FALLBACK_MODEL})`);

        const groqRequest = {
          model: GROQ_FALLBACK_MODEL,
          messages,
          temperature: safeTemp,
          max_tokens: Math.min(max_tokens ?? DEFAULT_MAX_TOKENS, GROQ_MAX_TOKENS),
          stream: isStream
        };

        const groqResponse = await axios.post(`${GROQ_API_BASE}/chat/completions`, groqRequest, {
          headers: {
            'Authorization': `Bearer ${GROQ_API_KEY}`,
            'Content-Type': 'application/json'
          },
          responseType: isStream ? 'stream' : 'json',
          timeout: 120000
        });

        console.log(`[PROVIDER USED] groq-fallback (${GROQ_FALLBACK_MODEL})`);
        return handleProviderResponse(groqResponse, model, isStream, res);
      }

      throw nimError;
    }
  } catch (error) {
    let errorDetail = error.message;
    if (error.response?.data && typeof error.response.data.on === 'function') {
      try {
        errorDetail = await new Promise((resolve) => {
          let raw = '';
          error.response.data.on('data', (chunk) => { raw += chunk.toString(); });
          error.response.data.on('end', () => {
            try { resolve(JSON.parse(raw)); } catch { resolve(raw || error.message); }
          });
          error.response.data.on('error', () => resolve(error.message));
        });
      } catch {
        errorDetail = error.message;
      }
    } else if (error.response?.data) {
      errorDetail = error.response.data;
    }

    console.error('Proxy error:', errorDetail);

    let errorMessage;
    if (typeof errorDetail === 'string') errorMessage = errorDetail;
    else if (errorDetail?.error?.message) errorMessage = errorDetail.error.message;
    else if (errorDetail?.message) errorMessage = errorDetail.message;
    else if (errorDetail) {
      try { errorMessage = JSON.stringify(errorDetail); } catch { errorMessage = 'Internal server error'; }
    } else errorMessage = 'Internal server error';

    res.status(error.response?.status || 500).json({
      error: { message: errorMessage, type: 'invalid_request_error', code: error.response?.status || 500 }
    });
  }
});

// Shared response handler for NIM and Groq responses (stream + non-stream)
function handleProviderResponse(response, model, stream, res) {
  if (stream) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    let buffer = '';
    let reasoningStarted = false;

    response.data.on('data', (chunk) => {
      buffer += chunk.toString();
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      lines.forEach(line => {
        if (line.startsWith('data: ')) {
          if (line.includes('[DONE]')) {
            res.write(line + '\n\n');
            return;
          }
          try {
            const data = JSON.parse(line.slice(6));
            if (data.choices?.[0]?.finish_reason) {
              console.log(`[STREAM END] finish_reason=${data.choices[0].finish_reason}`);
            }
            if (data.choices?.[0]?.delta) {
              const reasoning = data.choices[0].delta.reasoning_content;
              const content = data.choices[0].delta.content;

              if (SHOW_REASONING) {
                let combinedContent = '';
                if (reasoning && !reasoningStarted) {
                  combinedContent = '<think>\n' + reasoning;
                  reasoningStarted = true;
                } else if (reasoning) {
                  combinedContent = reasoning;
                }
                if (content && reasoningStarted) {
                  combinedContent += '</think>\n\n' + content;
                  reasoningStarted = false;
                } else if (content) {
                  combinedContent += content;
                }
                if (combinedContent) {
                  data.choices[0].delta.content = combinedContent;
                  delete data.choices[0].delta.reasoning_content;
                }
              } else {
                data.choices[0].delta.content = content || '';
                delete data.choices[0].delta.reasoning_content;
              }
            }
            res.write(`data: ${JSON.stringify(data)}\n\n`);
          } catch (e) {
            console.error('Skipped unparsable chunk:', line.slice(0, 200));
          }
        }
      });
    });

    response.data.on('end', () => {
      if (buffer.trim()) {
        res.write(buffer.startsWith('data: ') ? buffer + '\n\n' : buffer);
      }
      res.end();
    });
    response.data.on('error', (err) => {
      console.error('Stream error:', err);
      res.end();
    });
  } else {
    const openaiResponse = {
      id: `chatcmpl-${Date.now()}`,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: model,
      choices: response.data.choices.map(choice => {
        let fullContent = choice.message?.content || '';
        if (SHOW_REASONING && choice.message?.reasoning_content) {
          fullContent = '<think>\n' + choice.message.reasoning_content + '\n</think>\n\n' + fullContent;
        }
        return {
          index: choice.index,
          message: { role: choice.message.role, content: fullContent },
          finish_reason: choice.finish_reason
        };
      }),
      usage: response.data.usage || { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }
    };
    res.json(openaiResponse);
  }
}

// Catch-all for unsupported endpoints (Express 5-safe)
app.use((req, res) => {
  res.status(404).json({
    error: { message: `Endpoint ${req.path} not found`, type: 'invalid_request_error', code: 404 }
  });
});

app.listen(PORT, () => {
  console.log(`OpenAI to NVIDIA NIM Proxy running on port ${PORT}`);
  console.log(`Health check: http://localhost:${PORT}/health`);
  console.log(`Groq fallback: ${GROQ_API_KEY ? `enabled (${GROQ_FALLBACK_MODEL})` : 'disabled (set GROQ_API_KEY to enable)'}`);
});


const server = app.listen(PORT, '0.0.0.0', () => {
  console.log(`OpenAI to NVIDIA NIM Proxy running on port ${PORT}`);
  console.log(`Health check: http://localhost:${PORT}/health`);
  console.log(`Groq fallback: ${GROQ_API_KEY ? `enabled (${GROQ_FALLBACK_MODEL})` : 'disabled (set GROQ_API_KEY to enable)'}`);
});

process.on('SIGTERM', () => {
  console.log('SIGTERM received, closing server cleanly...');
  server.close(() => process.exit(0));
});
