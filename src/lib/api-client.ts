// API client that talks to Python backend
const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8001';

export async function apiRequest(endpoint: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(`${BACKEND_URL}${endpoint}`, {
    ...options,
    credentials: 'include', // Send cookies
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
  });

  return response;
}

// Auth API calls
export const authApi = {
  async register(email: string, password: string) {
    return apiRequest('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
  },

  async login(email: string, password: string) {
    return apiRequest('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
  },

  async logout() {
    return apiRequest('/api/auth/logout', {
      method: 'POST',
    });
  },

  async getUser() {
    return apiRequest('/api/auth/user');
  },

  async verifySession() {
    return apiRequest('/api/auth/verify-session');
  },

  async requestPasswordReset(email: string) {
    return apiRequest('/api/auth/password-reset/request', {
      method: 'POST',
      body: JSON.stringify({ email }),
    });
  },

  async confirmPasswordReset(token: string, new_password: string) {
    return apiRequest('/api/auth/password-reset/confirm', {
      method: 'POST',
      body: JSON.stringify({ token, new_password }),
    });
  },
};

// Document API calls
export const documentApi = {
  async upload(file: File) {
    const formData = new FormData();
    formData.append('file', file);

    return fetch(`${BACKEND_URL}/api/documents`, {
      method: 'POST',
      credentials: 'include',
      body: formData,
      // Don't set Content-Type header - browser will set it with boundary for FormData
    });
  },

  async process(documentId: string) {
    return apiRequest('/api/documents/process', {
      method: 'POST',
      body: JSON.stringify({ document_id: documentId }),
    });
  },

  async list() {
    return apiRequest('/api/documents');
  },

  async delete(documentId: string) {
    return apiRequest(`/api/documents/${documentId}`, {
      method: 'DELETE',
    });
  },

  async get(documentId: string) {
    return apiRequest(`/api/documents/${documentId}`);
  },
};

export interface AvailableModel {
  id: string;
  provider: string;
}

export interface ModelList {
  models: AvailableModel[];
  errors: Record<string, string>;
}

// Chat API calls
export const chatApi = {
  async listModels(): Promise<ModelList> {
    const response = await apiRequest('/api/models');
    if (!response.ok) {
      throw new Error('Failed to load models');
    }
    return response.json();
  },

  async sendMessage(conversationId: string, documentId: string, content: string, model?: string, useAgent?: boolean, provider?: string) {
    return apiRequest('/api/chat', {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: conversationId,
        document_id: documentId,
        content,
        model: model || 'gpt-5.1',
        provider,
        use_agent: useAgent ?? true
      }),
    });
  },

  async sendMessageStream(
    conversationId: string,
    documentId: string,
    content: string,
    model: string,
    provider: string | undefined,
    useAgent: boolean,
    onChunk: (chunk: string) => void,
    onStep: (step: { node: string; data: Record<string, unknown> }) => void,
    onDone: (data: Record<string, unknown>) => void,
    onError: (error: string) => void
  ) {
    const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8001';

    try {
      const response = await fetch(`${BACKEND_URL}/api/chat/stream`, {
        method: 'POST',
        credentials: 'include',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          conversation_id: conversationId,
          document_id: documentId,
          content,
          model: model || 'gpt-5.1',
          provider,
          use_agent: useAgent
        }),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(errorData.detail || errorData.error || 'Failed to start streaming');
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      if (!reader) {
        throw new Error('No response body reader available');
      }

      while (true) {
        const { done, value } = await reader.read();

        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || ''; // Keep incomplete line in buffer

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6));

              if (data.type === 'step_complete') {
                onStep({ node: data.node, data: data.data });
              } else if (data.type === 'chunk') {
                onChunk(data.content);
              } else if (data.type === 'done' || data.type === 'final_response') {
                console.log('[API Client] Received done/final_response event:', data.type, data);
                onDone(data);
                return;
              } else if (data.type === 'error') {
                const rawError = data.message || data.content || data.error || 'Unknown error occurred';
                // Clean up technical error messages for user-friendly display
                let userError = rawError;
                if (userError.includes('Incorrect API key') || userError.includes('invalid_api_key')) {
                  userError = 'Invalid API key. Please check your API key in Settings.';
                } else if (userError.includes('Rate limit')) {
                  userError = 'Rate limit exceeded. Please wait a moment and try again.';
                } else if (userError.includes('Answer generation failed')) {
                  userError = userError.replace('Answer generation failed: ', '');
                }
                onError(userError);
                return;
              }
            } catch (e) {
              console.error('Error parsing SSE data:', e, line);
            }
          }
        }
      }
    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : 'Streaming error occurred';
      console.error('Stream error details:', error);
      onError(errorMessage);
    }
  },
};

// Conversation API calls
export const conversationApi = {
  async list(groupByDocument: boolean = false) {
    const url = groupByDocument
      ? '/api/conversations?group_by_document=true'
      : '/api/conversations';
    return apiRequest(url);
  },

  async create(documentId: string) {
    return apiRequest('/api/conversations', {
      method: 'POST',
      body: JSON.stringify({ document_id: documentId }),
    });
  },

  async get(conversationId: string) {
    return apiRequest(`/api/conversations/${conversationId}`);
  },

  async delete(conversationId: string) {
    return apiRequest(`/api/conversations/${conversationId}`, {
      method: 'DELETE',
    });
  },
};

// User API calls
export const userApi = {
  async getProfile() {
    return apiRequest('/api/user/profile');
  },

  async updateProfile(email: string) {
    return apiRequest('/api/user/profile', {
      method: 'PUT',
      body: JSON.stringify({ email }),
    });
  },

  async updateAPIKey(provider: string, apiKey: string) {
    return apiRequest(`/api/user/apikey/${provider}`, {
      method: 'POST',
      body: JSON.stringify({ api_key: apiKey }),
    });
  },

  async checkAPIKey() {
    return apiRequest('/api/user/apikey/check');
  },

  async deleteAPIKey(provider: string) {
    return apiRequest(`/api/user/apikey/${provider}`, {
      method: 'DELETE',
    });
  },
};

// Config API calls
export const configApi = {
  async get() {
    return apiRequest('/api/config');
  },
};

// Admin API calls
export const adminApi = {
  /**
   * Get queue statistics
   */
  async getQueueStats() {
    return apiRequest('/api/admin/queue/stats');
  },

  /**
   * List jobs with optional filter
   */
  async listJobs(statusFilter?: string, limit: number = 100) {
    const params = new URLSearchParams();
    if (statusFilter) params.set('status_filter', statusFilter);
    params.set('limit', limit.toString());

    return apiRequest(`/api/admin/queue/jobs?${params.toString()}`);
  },

  /**
   * Get job details
   */
  async getJobDetails(jobId: string) {
    return apiRequest(`/api/admin/queue/jobs/${jobId}`);
  },

  /**
   * Retry a failed job
   */
  async retryJob(documentId: string) {
    return apiRequest(`/api/admin/queue/jobs/${documentId}/retry`, {
      method: 'POST',
    });
  },

  /**
   * Cancel a job
   */
  async cancelJob(jobId: string) {
    return apiRequest(`/api/admin/queue/jobs/${jobId}`, {
      method: 'DELETE',
    });
  },

  /**
   * Stream queue stats via SSE
   */
  createQueueStatsStream(): EventSource {
    return new EventSource(`${BACKEND_URL}/api/admin/queue/stream`, {
      withCredentials: true,
    });
  },
};

// Helper function to get JSON from response
export async function getJson(response: Response): Promise<unknown> {
  if (!response.ok) {
    const error = await response.json().catch(() => ({ error: response.statusText }));
    throw new Error(error.error || error.detail || 'Request failed');
  }
  return response.json();
}

/**
 * Get the PDF proxy URL for a document.
 *
 * This uses the backend proxy endpoint to bypass CORS issues when loading
 * PDFs from S3 on devices like iPads that enforce strict CORS policies.
 *
 * @param documentId - The document ID to fetch the PDF for
 * @returns The proxied PDF URL
 */
export function getPDFProxyUrl(documentId: string): string {
  const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8001';
  return `${BACKEND_URL}/api/documents/${documentId}/pdf`;
}

