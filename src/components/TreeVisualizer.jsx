import React from 'react';
import '../index.css';

function parseTree(expr) {
  expr = expr.trim();
  if (!expr.startsWith('(')) return { label: expr };

  let balance = 0;
  for (let i = 1; i < expr.length - 1; i++) {
    if (expr[i] === '(') balance++;
    else if (expr[i] === ')') balance--;
    else if (expr[i] === 'x' && balance === 0) {
      return {
        label: '×',
        left: parseTree(expr.slice(1, i - 1)),
        right: parseTree(expr.slice(i + 2, -1)),
      };
    }
  }

  return { label: expr };
}

function TreeNode({ node }) {
  if (!node) return null;

  return (
    <div className={`tree-node-wrapper ${node.left || node.right ? 'has-children' : ''}`}>
      <div className="node-box">{node.label}</div>
      {(node.left || node.right) && (
        <div className="tree-children-wrapper">
          <TreeNode node={node.left} />
          <TreeNode node={node.right} />
        </div>
      )}
    </div>
  );
}

export default function TreeVisualizer({ parenthesization }) {
  const tree = parseTree(parenthesization);
  return (
    <div className="tree-outer">
      <TreeNode node={tree} />
    </div>
  );
}
