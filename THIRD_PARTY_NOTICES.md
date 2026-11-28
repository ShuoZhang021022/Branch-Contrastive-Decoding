# Third-party notices

The experiment uses the following third-party model and datasets. Original source identifiers and immutable revisions are retained in the published configuration. Question data and individual run records are retained privately and are not bundled with this repository.

| Material | Source | Notice |
|---|---|---|
| Qwen3-8B and tokenizer | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Model weights and tokenizer are downloaded separately. The upstream Apache-2.0 license text is preserved in `licenses/Qwen3-8B-LICENSE.txt`. |
| GSM8K | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), [original repository](https://github.com/openai/grade-school-math) | MIT notice, copyright 2021 OpenAI, in `licenses/GSM8K-LICENSE.txt`. |
| Original MATH data | [hendrycks/math](https://github.com/hendrycks/math), [EleutherAI mirror](https://huggingface.co/datasets/EleutherAI/hendrycks_math) | Upstream MIT notice, copyright 2021 Dan Hendrycks, in `licenses/MATH-LICENSE.txt`. |
| MATH-500 subset | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Selected MATH test problems; upstream MATH notice is retained. The subset card does not supply a separate license declaration. |

Dataset files are obtained from the upstream sources when preparing a new run. Third-party materials retain their own terms; this repository does not relicense them. Python dependencies are installed from their upstream distributions, and their licenses remain with those distributions.

No repository-wide license for the original implementation and documentation has been selected for this release. Public visibility should not be read as a grant of an unspecified license.
