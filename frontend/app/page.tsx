'use client';

import React, { useState, useEffect } from 'react';

interface StatusInfo {
  status: string;
  progress: number;
  message: string;
}

interface QueryResponseData {
  answer: string;
  context_timestamps: number[];
  context_files: string[];
  model_used: string;
}

export default function VideoRAGDashboard() {
  const [file, setFile] = useState<File | null>(null);
  const [videoId, setVideoId] = useState<string>('');
  const [statusInfo, setStatusInfo] = useState<StatusInfo>({ status: 'IDLE', progress: 0, message: 'Awaiting ingestion pipeline.' });
  const [query, setQuery] = useState<string>('');
  const [loadingQuery, setLoadingQuery] = useState<boolean>(false);
  const [result, setResult] = useState<QueryResponseData | null>(null);
  const [errorMessage, setErrorMessage] = useState<string>('');

  // Track status updates using asynchronous polling loops
  useEffect(() => {
    if (!videoId || statusInfo.status === 'COMPLETE' || statusInfo.status === 'FAILED') return;

    const interval = setInterval(async () => {
      try {
        const res = await fetch(`http://127.0.0.1:8000/status/${videoId}`);
        if (!res.ok) throw new Error("Status tracking port unavailable.");
        const data = await res.json();
        setStatusInfo({ status: data.status, progress: data.progress, message: data.message });
      } catch (err) {
        console.error("Poller connection exception:", err);
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [videoId, statusInfo.status]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setVideoId('');
      setResult(null);
      setStatusInfo({ status: 'IDLE', progress: 0, message: 'File loaded locally. Ready to run.' });
    }
  };

  const executePipeline = async () => {
    if (!file) return;
    setErrorMessage('');
    setStatusInfo({ status: 'QUEUED', progress: 0.1, message: 'Job appended to engine worker queue.' });

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch("http://127.0.0.1:8000/upload_video/", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error("File submission rejected by host pipeline.");
      const data = await res.json();
      setVideoId(data.video_id);
    } catch (err: any) {
      setStatusInfo({ status: 'FAILED', progress: 0, message: err.message || 'Network fetch failure.' });
    }
  };

  const queryModelContext = async () => {
    if (!query || !videoId) return;
    setLoadingQuery(true);
    setErrorMessage('');
    setResult(null);

    try {
      const res = await fetch("http://127.0.0.1:8000/query_video/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, video_id: videoId })
      });
      if (!res.ok) throw new Error("Response processing fault generated inside matrix.");
      const data = await res.json();
      setResult(data);
    } catch (err: any) {
      setErrorMessage(err.message || "Failed to process question context logic.");
    } finally {
      setLoadingQuery(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 p-8 font-sans">
      <header className="max-w-6xl mx-auto mb-10 border-b border-slate-800 pb-6">
        <h1 className="text-3xl font-bold text-white flex items-center gap-2">
          🎬 Video RAG Analytics Studio
        </h1>
        <p className="text-slate-400 text-sm mt-1">Decoupled Multimodal Retrieval Augmented Generation Engine</p>
      </header>

      <main className="max-w-6xl mx-auto grid grid-cols-1 md:grid-cols-3 gap-8">
        {/* Left Control Columns */}
        <div className="md:col-span-1 flex flex-col gap-6">
          {/* Phase 1: Video Ingestion Card */}
          <div className="bg-slate-800 rounded-xl p-6 border border-slate-700 shadow-md">
            <h2 className="text-lg font-semibold text-white mb-4">1. Video Ingestion</h2>
            <input 
              type="file" 
              accept="video/*" 
              onChange={handleFileChange}
              className="block w-full text-sm text-slate-400 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-slate-700 file:text-slate-200 hover:file:bg-slate-600 cursor-pointer mb-4"
            />
            <button 
              onClick={executePipeline}
              disabled={!file || (statusInfo.status !== 'IDLE' && statusInfo.status !== 'FAILED')}
              className="w-full py-2.5 px-4 bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-700 disabled:text-slate-500 font-semibold rounded-md transition duration-200 text-white shadow"
            >
              Execute Processing Pipeline
            </button>

            {/* Ingestion Pipeline State Display */}
            {statusInfo.status !== 'IDLE' && (
              <div className="mt-5 border-t border-slate-700 pt-4">
                <div className="flex justify-between text-xs font-semibold mb-1 text-slate-300">
                  <span>Engine State: {statusInfo.status}</span>
                  <span>{Math.round(statusInfo.progress * 100)}%</span>
                </div>
                <div className="w-full bg-slate-700 h-2 rounded-full overflow-hidden">
                  <div 
                    className="bg-emerald-500 h-full transition-all duration-500 rounded-full" 
                    style={{ width: `${statusInfo.progress * 100}%` }}
                  />
                </div>
                <p className="text-xs text-slate-400 mt-2 italic">{statusInfo.message}</p>
              </div>
            )}
          </div>

          {/* Phase 2: Query Context Panel */}
          <div className="bg-slate-800 rounded-xl p-6 border border-slate-700 shadow-md">
            <h2 className="text-lg font-semibold text-white mb-4">2. Vector Search Query</h2>
            <textarea 
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              disabled={statusInfo.status !== 'COMPLETE'}
              placeholder="Ask a question about the video contents..."
              className="w-full h-24 p-3 rounded-md bg-slate-900 border border-slate-700 text-sm text-slate-200 focus:outline-none focus:border-emerald-500 disabled:bg-slate-950 disabled:text-slate-600 resize-none mb-4"
            />
            <button 
              onClick={queryModelContext}
              disabled={!query || statusInfo.status !== 'COMPLETE' || loadingQuery}
              className="w-full py-2.5 px-4 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 disabled:text-slate-500 font-semibold rounded-md transition duration-200 text-white shadow"
            >
              {loadingQuery ? 'Inference active...' : 'Query Model Context'}
            </button>
          </div>
        </div>

        {/* Right Execution Display Module */}
        <div className="md:col-span-2 flex flex-col">
          <div className="bg-slate-800 rounded-xl p-6 border border-slate-700 shadow-md flex-1 flex flex-col">
            <h2 className="text-lg font-semibold text-white mb-4">3. Execution Outputs</h2>
            
            {/* Fallback States */}
            {!result && !errorMessage && !loadingQuery && (
              <div className="flex-1 flex items-center justify-center border-2 border-dashed border-slate-700 rounded-lg p-8 text-center">
                <p className="text-slate-500 text-sm">Awaiting video upload indexing sequence execution.</p>
              </div>
            )}

            {loadingQuery && (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-center gap-3">
                <div className="w-8 h-8 border-4 border-indigo-500 border-t-transparent rounded-full animate-spin" />
                <p className="text-slate-400 text-sm">Querying cross-modal matching frames and generating reasoning context map...</p>
              </div>
            )}

            {errorMessage && (
              <div className="p-4 bg-red-900/40 border border-red-700 rounded-lg text-red-200 text-sm mb-4">
                <strong>Inference Failure:</strong> {errorMessage}
              </div>
            )}

            {/* Complete Result Visualization */}
            {result && !loadingQuery && (
              <div className="flex flex-col gap-6 flex-1">
                <div className="bg-slate-900 rounded-lg p-4 border border-slate-700">
                  <span className="text-xs uppercase tracking-wider font-bold text-slate-500 block mb-1">
                    LOCAL VLM RESPONSE INSIGHT ({result.model_used})
                  </span>
                  <p className="text-slate-200 text-sm leading-relaxed whitespace-pre-line">{result.answer}</p>
                </div>

                <div className="mt-auto">
                  <span className="text-xs uppercase tracking-wider font-bold text-slate-500 block mb-3">
                    Retrieved Core Context Frames (Temporal Window)
                  </span>
                  <div className="grid grid-cols-3 gap-4">
                    {result.context_files.map((fileUrl, index) => (
                      <div key={index} className="bg-slate-900 rounded-lg overflow-hidden border border-slate-700 relative group shadow">
                        <img 
                          src={`http://127.0.0.1:8000/${fileUrl}`} 
                          alt={`Context sequence slice ${index}`}
                          className="w-full h-32 object-cover"
                        />
                        <div className="absolute bottom-0 left-0 right-0 bg-slate-950/80 p-1.5 text-center border-t border-slate-800">
                          <span className="text-[10px] text-slate-400 font-mono">
                            Frame Index (t={result.context_timestamps[index]}s)
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}