# Gold relabelling guidelines

These are the rules for the "gold" labels of 300 test complaints (`report/tables/gold_labels.csv`). The goal is to measure:
- how well the models do against a careful reading of the text;
- how often the consumer's own choice disagrees with such a reading.

**Blind.** The annotator sees only the complaint text. The consumer label, the sub-issue and all model predictions stay hidden until every item is labelled.

**One label: the main problem.** It is the problem the consumer wants fixed, the reason they complain now. It is not the background story.

## Codes
| Code | Label | Use when the main problem is… |
|---|---|---|
| P | Problem with a purchase shown on your statement | a charge on the statement: unauthorized or fraudulent transaction, merchant dispute, chargeback, refund from a merchant not credited, the issuer not resolving such a dispute |
| OF | Other features, terms, or problems | rewards/points/miles, customer service in general, balance transfer, cash advance, privacy, add-on products, card benefits and perks, other card terms |
| F | Fees or interest | a fee or interest charged or not refunded, APR increase, interest calculation |
| G | Getting a credit card | applying, denial, delay, card opened without consent (identity theft *new account*), unrequested card, replacement card not received |
| PAY | Problem when making payments | payment not credited/misapplied, autopay, payment method problems, bill not received |
| INV | Problem with a company's investigation into an existing problem | the consumer **already disputed** a credit-report item with the card company and complains about how that dispute/investigation was handled (no result, did not fix, took too long, could not submit a dispute) |
| C | Closing your account | account closed or suspended by the company, or the consumer cannot close it |
| A | Advertising and marketing, including promotional offers | advertised bonus/promo rate/offer not honoured, misleading advertising |
| O | Other | trouble using the card (declined, not working, credit limit), **incorrect information on a credit report** (no prior dispute mentioned), hardship / can't pay, improper use of a report, identity-theft protection, fraud alerts, debt-collection-like issues |

## Tie-break rules
1. **Credit report items.**
   - "This item on my report is wrong, remove it" → **O**.
   - "I disputed it and they did not fix it / did not respond / took too long" → **INV**.
   - A request to investigate is not yet an investigation complaint.
2. **Fraud.**
   - Unauthorized charges on an existing card → **P**.
   - A new account opened in the consumer's name → **G**.
   - A fraud claim that was denied stays **P**, because the dispute is about charges.
3. **Refunds.**
   - A refund from a merchant not credited → **P**.
   - A credit balance not returned after closing → **C** if closing is the context, otherwise **OF**.
4. **Rewards travel portals** (booking made with points or through the card's travel service) → **OF**. The exception is when the consumer disputes a charge on the statement → **P**.
5. **Late payment reported because a payment was misapplied** → **PAY**: the cause is the payment.
6. **Account closed and fees then charged** → pick the one the consumer asks to fix.
7. **Clarity flag.**
   - `clear` when one label is obviously right.
   - `ambiguous` when two labels are defensible or the text is too vague; the gold label is then the better of the two.

## Second set: 600 more complaints for the ambiguity task
`report/tables/gold2_labels.csv` (IDs in `gold2_ids.csv`) adds 300 validation and 300 test complaints, labelled blind with the same rules. Two columns are added:
- `alt` is the second defensible label. It is filled for every `ambiguous` complaint and left empty for every `clear` one.
- `ambiguous` is used only when a careful analyst could really pick the second label. Background details, consequences such as a lower credit score, and legal citations do not make a complaint ambiguous.

The validation half tunes the ambiguity thresholds; the test half and the first 300 test complaints are used only for the final scores (`src/ambiguity_eval.py`).
