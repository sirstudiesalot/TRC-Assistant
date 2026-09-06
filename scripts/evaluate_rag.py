#!/usr/bin/env python3
"""Evaluate retrieval quality against a small golden question set.

Usage:
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --compare --output report.html
    python scripts/evaluate_rag.py --quick

Edit TEST_CASES below with questions relevant to your PDFs.
"""

import asyncio
import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import setup_logging
from app.services.rag_chain import RAGChain
from app.services.vector_store import get_vector_store

# ============================================================
# TEST CASES - Edit these for your domain
# ============================================================
TEST_CASES: List[Dict[str, Any]] = [
    {
        "query": "Am I legal in Poland while waiting for a decision?",
        "expect_keywords": ["legal", "decision", "pobyt"],
        "description": "Legality during decision waiting period"
    },
    {
        "query": "Am I legal in Poland while waiting?",  # The paraphrase case!
        "expect_keywords": ["legal", "waiting"],
        "description": "Paraphrase of waiting for decision"
    },
    {
        "query": "How do I apply for the Karta Polaka?",
        "expect_keywords": ["karta polaka", "apply"],
        "description": "Karta Polaka application"
    },
    {
        "query": "What is the capital of France?",  # Negative test
        "expect_keywords": [],
        "expect_no_sources": True,
        "description": "Out-of-domain question (should return fallback)"
    },
    {
        "query": "Who can be an inviting party?",
        "expect_keywords": ["inviting", "zapraszający"],
        "description": "Inviting party definition"
    },
    {
        "query": "Can I work while studying in Poland?",
        "expect_keywords": ["work", "student", "hours"],
        "description": "Student work rights"
    },
]


# ============================================================
# EVALUATION FUNCTIONS
# ============================================================

async def test_single_query(chain: RAGChain, query: str) -> Dict[str, Any]:
    """Test a single query and return structured result"""
    try:
        result = await chain.generate(query, [])
        return {
            "success": True,
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "engine": result.get("engine", "unknown"),
            "metadata": result.get("metadata", {}),
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "answer": "",
            "sources": [],
            "engine": "error",
            "metadata": {},
            "error": str(e)
        }


def evaluate_result(result: Dict[str, Any], case: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a single result against test case expectations"""
    query = case["query"]
    expected_keywords = case.get("expect_keywords", [])
    expect_no_sources = case.get("expect_no_sources", False)

    # Check if sources were found
    sources_found = bool(result.get("sources", []))

    # Check keywords (if any expected)
    answer = result.get("answer", "").lower()
    keyword_hits = []
    for kw in expected_keywords:
        hit = kw.lower() in answer
        keyword_hits.append(hit)

    keywords_ok = all(keyword_hits) if expected_keywords else True

    # For negative tests, expect NO sources
    if expect_no_sources:
        passed = not sources_found
    else:
        # Normal test: need sources AND keywords (if specified)
        passed = sources_found and keywords_ok

    return {
        "passed": passed,
        "sources_found": sources_found,
        "keyword_hits": keyword_hits,
        "keywords_ok": keywords_ok,
        "expect_no_sources": expect_no_sources,
        "n_sources": len(result.get("sources", [])),
        "engine": result.get("engine", "unknown"),
        "answer_preview": result.get("answer", "")[:200],
    }


def print_result(case: Dict[str, Any], eval_result: Dict[str, Any], index: int, total: int):
    """Pretty print a single evaluation result"""
    status = "✅ PASS" if eval_result["passed"] else "❌ FAIL"
    query = case["query"]

    print(f"\n[{index}/{total}] {status} - {query[:60]}")
    print(f"    Description: {case.get('description', 'N/A')}")
    print(f"    Sources: {eval_result['n_sources']} | Engine: {eval_result['engine']}")

    if case.get("expect_keywords"):
        hits = eval_result["keyword_hits"]
        total_kw = len(hits)
        hit_count = sum(hits)
        print(f"    Keywords: {hit_count}/{total_kw} - {case['expect_keywords']}")

    if case.get("expect_no_sources"):
        print(f"    Expected NO sources: {'✅' if eval_result['sources_found'] == False else '❌'}")

    print(f"    Answer: {eval_result['answer_preview']}...")


# ============================================================
# MAIN EVALUATION
# ============================================================

async def run_evaluation(use_rewriter: bool = True, use_hybrid: bool = True,
                         test_cases: List[Dict] = None) -> Dict[str, Any]:
    """Run evaluation with given settings"""
    if test_cases is None:
        test_cases = TEST_CASES

    chain = RAGChain(use_query_rewriter=use_rewriter, use_hybrid=use_hybrid)

    results = []
    for i, case in enumerate(test_cases, 1):
        result = await test_single_query(chain, case["query"])
        eval_result = evaluate_result(result, case)
        eval_result["case"] = case
        eval_result["raw_result"] = result
        results.append(eval_result)

        print_result(case, eval_result, i, len(test_cases))

    # Summary
    passed = sum(1 for r in results if r["passed"])
    total = len(results)

    return {
        "passed": passed,
        "total": total,
        "score": passed / total if total > 0 else 0,
        "results": results,
        "config": {
            "use_rewriter": use_rewriter,
            "use_hybrid": use_hybrid,
        }
    }


async def compare_evaluation(test_cases: List[Dict] = None) -> Dict[str, Any]:
    """Compare with and without rewriter"""
    if test_cases is None:
        test_cases = TEST_CASES

    print("\n" + "=" * 70)
    print("🔵 EVALUATION WITH QUERY REWRITER")
    print("=" * 70)
    with_rewriter = await run_evaluation(use_rewriter=True, use_hybrid=True, test_cases=test_cases)

    print("\n" + "=" * 70)
    print("🔴 EVALUATION WITHOUT QUERY REWRITER")
    print("=" * 70)
    without_rewriter = await run_evaluation(use_rewriter=False, use_hybrid=False, test_cases=test_cases)

    # Compare
    print("\n" + "=" * 70)
    print("📊 COMPARISON SUMMARY")
    print("=" * 70)
    print(f"\nWith Rewriter:  {with_rewriter['passed']}/{with_rewriter['total']} ({with_rewriter['score'] * 100:.1f}%)")
    print(
        f"Without Rewriter: {without_rewriter['passed']}/{without_rewriter['total']} ({without_rewriter['score'] * 100:.1f}%)")

    improvement = (with_rewriter['score'] - without_rewriter['score']) * 100
    if improvement > 0:
        print(f"\n✅ Query Rewriter improved score by {improvement:.1f}%")
    elif improvement < 0:
        print(f"\n⚠️ Query Rewriter decreased score by {abs(improvement):.1f}%")
    else:
        print(f"\n➡️ No change in score")

    return {
        "with_rewriter": with_rewriter,
        "without_rewriter": without_rewriter,
        "improvement": improvement
    }


def generate_html_report(comparison: Dict[str, Any], output_path: str):
    """Generate HTML report from comparison results"""
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>RAG Evaluation Report</title>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; background: #f0f2f5; }}
            .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #1a1a2e; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }}
            h2 {{ color: #2d4059; margin-top: 30px; }}
            .summary {{ display: flex; gap: 20px; margin: 20px 0; flex-wrap: wrap; }}
            .card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; flex: 1; min-width: 200px; border-left: 4px solid #4CAF50; }}
            .card.fail {{ border-left-color: #f44336; }}
            .card h3 {{ margin: 0; color: #555; }}
            .card .score {{ font-size: 32px; font-weight: bold; margin: 10px 0; }}
            .pass {{ color: #4CAF50; }}
            .fail {{ color: #f44336; }}
            table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
            th, td {{ padding: 12px; border: 1px solid #ddd; text-align: left; }}
            th {{ background: #2d4059; color: white; }}
            tr:nth-child(even) {{ background: #f8f9fa; }}
            .keyword-hit {{ background: #e8f5e9; }}
            .keyword-miss {{ background: #ffebee; }}
            .timestamp {{ color: #888; font-size: 0.9em; }}
            .improvement {{ font-size: 1.2em; padding: 10px; background: #e3f2fd; border-radius: 5px; margin: 15px 0; }}
            .improvement.positive {{ background: #e8f5e9; }}
            .improvement.negative {{ background: #ffebee; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧠 RAG Evaluation Report</h1>
            <p class="timestamp">Generated: {datetime.now().isoformat()}</p>

            <div class="summary">
                <div class="card">
                    <h3>With Rewriter</h3>
                    <div class="score">{comparison['with_rewriter']['passed']}/{comparison['with_rewriter']['total']}</div>
                    <div>Score: {comparison['with_rewriter']['score'] * 100:.1f}%</div>
                </div>
                <div class="card">
                    <h3>Without Rewriter</h3>
                    <div class="score">{comparison['without_rewriter']['passed']}/{comparison['without_rewriter']['total']}</div>
                    <div>Score: {comparison['without_rewriter']['score'] * 100:.1f}%</div>
                </div>
                <div class="card {'pass' if comparison['improvement'] > 0 else 'fail' if comparison['improvement'] < 0 else ''}">
                    <h3>Improvement</h3>
                    <div class="score">{comparison['improvement']:+.1f}%</div>
                </div>
            </div>

            <div class="improvement {'positive' if comparison['improvement'] > 0 else 'negative' if comparison['improvement'] < 0 else ''}">
                {'✅ Query Rewriter improved score by ' if comparison['improvement'] > 0 else
    '⚠️ Query Rewriter decreased score by ' if comparison['improvement'] < 0 else
    '➡️ No change in score'}
                {abs(comparison['improvement']):.1f}%
            </div>
    """

    # Add detailed tables
    for mode, data in [("With Rewriter", comparison["with_rewriter"]),
                       ("Without Rewriter", comparison["without_rewriter"])]:
        results = data["results"]
        html += f"<h2>{mode} - {data['passed']}/{data['total']}</h2>"
        html += "<table><tr><th>#</th><th>Query</th><th>Sources</th><th>Keywords</th><th>Engine</th><th>Status</th></tr>"

        for i, r in enumerate(results, 1):
            case = r["case"]
            query = case.get("description", case["query"][:40])
            keywords = case.get("expect_keywords", [])
            hits = sum(r["keyword_hits"]) if r["keyword_hits"] else 0
            total_kw = len(keywords) if keywords else 1
            status = "✅" if r["passed"] else "❌"

            html += f"""
            <tr>
                <td>{i}</td>
                <td>{query}</td>
                <td>{r['n_sources']}</td>
                <td class="{'keyword-hit' if hits >= total_kw / 2 else 'keyword-miss'}">{hits}/{total_kw}</td>
                <td>{r['engine']}</td>
                <td>{status}</td>
            </tr>
            """
        html += "</table>"

    html += """
        </div>
    </body>
    </html>
    """

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# ============================================================
# COMMAND LINE
# ============================================================

async def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality")
    parser.add_argument("--compare", action="store_true", help="Compare with and without rewriter")
    parser.add_argument("--output", type=str, help="Output HTML report path")
    parser.add_argument("--quick", action="store_true", help="Quick mode (fewer test cases)")
    parser.add_argument("--no-rewriter", action="store_true", help="Disable query rewriter")
    args = parser.parse_args()

    setup_logging()

    # Get test cases
    test_cases = TEST_CASES[:2] if args.quick else TEST_CASES

    # Check store
    store = get_vector_store()
    print(f"Vector store contains {store.count()} chunks.\n")

    if store.count() == 0:
        print("⚠️ Nothing ingested yet — run scripts/ingest_pdfs.py first.")
        return

    if args.compare:
        # Run comparison
        comparison = await compare_evaluation(test_cases)

        if args.output:
            generate_html_report(comparison, args.output)
            print(f"\n✅ Report saved to: {args.output}")

    else:
        # Single run
        use_rewriter = not args.no_rewriter
        result = await run_evaluation(
            use_rewriter=use_rewriter,
            use_hybrid=use_rewriter,  # Hybrid follows rewriter
            test_cases=test_cases
        )

        print(f"\n{'=' * 70}")
        print(f"📊 Final Score: {result['passed']}/{result['total']} ({result['score'] * 100:.1f}%)")
        print(f"{'=' * 70}")


if __name__ == "__main__":
    asyncio.run(main())