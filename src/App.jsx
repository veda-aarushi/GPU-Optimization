import React, { useState } from 'react';
import TreeVisualizer from './components/TreeVisualizer';

export default function App() {
  const [dimensions, setDimensions] = useState('');
  const [treeExpr, setTreeExpr] = useState('');

  const handleCompute = async () => {
    const res = await fetch('http://localhost:5000/optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dimensions }),
    });

    const data = await res.json();
    setTreeExpr(data.parenthesization || '');
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      <div className="lg:w-1/3 bg-white shadow p-6">
        <h1 className="text-2xl font-bold mb-4">Matrix Chain Optimizer</h1>
        <input
          type="text"
          placeholder="Enter dimensions, e.g. 10,30,5,60"
          className="w-full border border-gray-300 rounded p-2 mb-4"
          value={dimensions}
          onChange={(e) => setDimensions(e.target.value)}
        />
        <button
          className="bg-blue-600 text-white px-4 py-2 rounded hover:bg-blue-700"
          onClick={handleCompute}
        >
          Compute Optimal Order
        </button>

        {treeExpr && (
          <div className="mt-6">
            <p className="text-sm text-gray-600 mb-1">Optimal Parenthesization:</p>
            <pre className="bg-gray-100 p-2 rounded text-sm">{treeExpr}</pre>
          </div>
        )}
      </div>

      <div className="lg:w-2/3 flex justify-center items-start p-6 overflow-auto">
        {treeExpr && <TreeVisualizer parenthesization={treeExpr} />}
      </div>
    </div>
  );
}
