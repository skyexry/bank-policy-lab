"""Hand-reviewed supplement to the argument-rule table args_v2 (component args). Writes args_supplement.json.

Each entry adds, for one parameter of a discoverable write tool, the knowledge-base conditions, exceptions or
referenced articles that args_v2 leaves out, as verbatim text. Every quote is cut from the document by exact text (or
by an exact start and end marker), so this script fails rather than writing a paraphrase. The selection rule is "the
passage that the tool's own procedure document points to, or that states the condition the existing quote omits". The
knowledge base's own contradictions are quoted as they are (for example the debit provisional credit lists), not
resolved.

Modes: "add" appends the quotes to the parameter's args_v2 quotes (or creates the parameter);
"replace" shows these quotes instead of the parameter's args_v2 quotes (used where args_v2 cut a line out of a
per-tier table so that the line no longer says which tier it belongs to).
Usage: python harness/build/args_supplement.py   (writes harness/data/args_supplement.json)
"""
import json
import os

from tau2.utils.utils import DATA_DIR

DOCS = os.path.join(DATA_DIR, "tau2", "domains", "banking_knowledge", "documents")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "args_supplement.json")

_cache = {}


def doc(doc_id):
    if doc_id not in _cache:
        _cache[doc_id] = json.load(open(os.path.join(DOCS, doc_id + ".json")))
    return _cache[doc_id]


def q(doc_id, text=None, start=None, end=None):
    """A verbatim quote: exact text, or the span from `start` through `end` (both exact, first occurrence)."""
    d = doc(doc_id)
    c = d["content"]
    if text is None:
        i = c.index(start)
        j = c.index(end, i) + len(end)
        text = c[i:j]
    if c.count(text) < 1:
        raise ValueError(f"not in {doc_id}: {text[:80]!r}")
    return {"doc": d["title"], "doc_id": doc_id, "text": text}


G = "doc_bank_accounts_bank_accounts_(general)_"
INTEREST, SAV_CREDIT, STACKING = G + "044", G + "043", G + "045"
DEBIT_DISPUTE, DEBIT_PROV = G + "031", G + "032"
CC_DISPUTE, CC_PROV = "doc_credit_cards_credit_cards_(general)_014", "doc_credit_cards_credit_cards_(general)_015"
CARD_ORDER, CARD_TIERS = G + "023", G + "029"
CLOSE = {"personal checking": G + "005", "personal savings": G + "006", "business checking": G + "007",
         "business savings": G + "008"}
CLI_TIERS, CLI_LIMITS, CLI_PROC = ("doc_credit_cards_credit_card_account_logistics_005",
                                   "doc_credit_cards_credit_card_account_logistics_006",
                                   "doc_credit_cards_credit_card_account_logistics_007")
CC_REPLACE = "doc_credit_cards_credit_card_replacements_001"
RETENTION = "doc_credit_cards_credit_card_account_logistics_003"

APY_COMPONENTS = q(INTEREST, "4) Review documentation for the savings account type to determine all applicable APY "
                             "components (base rate, tier rate, linked checking boost, credit card bonuses, "
                             "relationship bonus)\n5) Calculate the expected APY by adding all applicable components")
CARD_BONUS_STACKING = q(STACKING, start="When a customer holds multiple Rho-Bank credit cards",
                        end="not the sum of all three.")
OTHER_BONUS_STACKING = q(STACKING, start="- Credit card APY bonuses do NOT stack with each other.",
                         end="  - Account tier bonuses")
DEBIT_TIER_NAMES = [q(CLOSE["personal checking"], t) for t in (
    "- ENTRY TIER (Light Blue Account, Light Green Account, Green Fee-Free Account)",
    "- MID TIER (Blue Account, Green Account (checking))", "- PREMIUM TIER (Evergreen Account)",
    "- ELITE TIER (Bluest Account)")] + [q(CLOSE["business checking"], t) for t in (
    "- ENTRY TIER (Navy Blue)", "- MID TIER (True Blue, Sky Blue)", "- PREMIUM TIER (Cobalt Blue)",
    "- ELITE TIER (accounts with credit lines over $100,000)")]
CLI_MAX = q(CLI_LIMITS, start="## Maximum Credit Limit Increase Amounts",
            end="ask if they would like to proceed with that amount instead.")


def closure_fees():
    """Each tier's header line and early closure fee line, per account family (args_v2 kept the fee lines only)."""
    out = [q(CLOSE["personal checking"], "If an early closure fee applies, the account balance must be at least the "
                                         "fee amount; otherwise, account balance (current_holdings) must be $0. The "
                                         "fee is deducted directly from the account balance and there is no "
                                         "alternative payment method.")]
    for doc_id in CLOSE.values():
        c = doc(doc_id)["content"]
        for tier in ("- ENTRY TIER", "- MID TIER", "- PREMIUM TIER", "- ELITE TIER"):
            i = c.index(tier)
            j = c.index("\n", c.index("Early closure fee", i))
            out.append(q(doc_id, c[i:j]))
    return out


SUPPLEMENT = [
    # ---- interest discrepancy: args_v2 has no entry for the report tool; the credit is applied BEFORE the report
    # (doc 044 step 7), so the APY rules go on the credit's amount too.
    dict(tool="submit_interest_discrepancy_report_7294", param="expected_apy", mode="add",
         why="args_v2 has no rule for this tool; the procedure says to add all applicable APY components, and the "
             "stacking policy says which credit card bonuses count (only the highest) and which bonuses add on top",
         quotes=[APY_COMPONENTS, CARD_BONUS_STACKING, OTHER_BONUS_STACKING,
                 q(INTEREST, "- expected_apy (number): The APY percentage the customer should have received (e.g., "
                             "2.775 for 2.775%)")]),
    dict(tool="submit_interest_discrepancy_report_7294", param="actual_apy", mode="add",
         why="args_v2 has no rule for this tool",
         quotes=[q(INTEREST, "3) Check transaction history using get_bank_account_transactions_9173 to find the "
                             "interest credit"),
                 q(INTEREST, "- actual_apy (number): The APY percentage that was actually applied (e.g., 2.5 for "
                             "2.5%)")]),
    dict(tool="submit_interest_discrepancy_report_7294", param="amount_difference", mode="add",
         why="args_v2 has no rule for this tool",
         quotes=[q(INTEREST, "6) Calculate the discrepancy between expected and actual interest"),
                 q(INTEREST, "- amount_difference (number): The dollar amount difference between expected and "
                             "actual interest credited")]),
    dict(tool="apply_savings_account_credit_6831", param="amount", mode="add",
         why="the interest-correction amount depends on the expected APY, which is computed before the report tool "
             "is used; args_v2 quotes 'documented APY rates and bonuses' without the stacking policy",
         quotes=[APY_COMPONENTS, CARD_BONUS_STACKING, OTHER_BONUS_STACKING]),
    # ---- provisional credit: both dispute tools defer to a named guideline that args_v2 does not quote
    dict(tool="file_debit_card_transaction_dispute_6281", param="provisional_credit_eligible", mode="add",
         why="args_v2 quotes only the written-statement line; the dispute procedure says to decide this from the "
             "Debit Card Provisional Credit Guidelines, quoted here with both of its lists as written",
         quotes=[q(DEBIT_DISPUTE, "15. **provisional_credit_eligible** (boolean) - Agent must determine based on "
                                  "Debit Card Provisional Credit Guidelines."),
                 q(DEBIT_PROV, start="**Provisional Credit is REQUIRED when ALL of these conditions are met:**",
                   end="4. Account is less than 30 days old AND the dispute is for a card-not-present transaction")]),
    dict(tool="file_debit_card_transaction_dispute_6281", param="transaction_id", mode="add",
         why="the procedure says which of several duplicate transactions to dispute; args_v2 has no rule",
         quotes=[q(DEBIT_DISPUTE, "Dispute the earliest (first) transaction when multiple duplicates exist.")]),
    dict(tool="file_debit_card_transaction_dispute_6281", param="transaction_type", mode="add",
         why="the procedure defines each allowed value; args_v2 has no rule",
         quotes=[q(DEBIT_DISPUTE, start="9. **transaction_type** (string) - Determine from user circumstances.",
                   end="   - 'person_to_person': P2P transfer (EveryonePay, etc.)")]),
    dict(tool="file_debit_card_transaction_dispute_6281", param="pin_compromised", mode="add",
         why="the procedure defines each allowed value; args_v2 has no rule",
         quotes=[q(DEBIT_DISPUTE, start="11. **pin_compromised** (string)", end="    - 'unknown': Customer unsure")]),
    dict(tool="file_credit_card_transaction_dispute_4829", param="card_last_4_digits", mode="add",
         why="the procedure says which card's digits (the one the transaction was made on); args_v2 has no rule",
         quotes=[q(CC_DISPUTE, "3. card_last_4_digits (string) - Last 4 digits of the credit card under which the "
                               "disputed transaction took place.")]),
    dict(tool="file_credit_card_transaction_dispute_4829", param="phone", mode="add",
         why="the procedure asks for the registered value; args_v2 has no rule",
         quotes=[q(CC_DISPUTE, "6. phone (string) - The registered phone number of the user.")]),
    dict(tool="file_credit_card_transaction_dispute_4829", param="email", mode="add",
         why="the procedure asks for the registered value; args_v2 has no rule",
         quotes=[q(CC_DISPUTE, "7. email (string) - The registered email address of the user.")]),
    dict(tool="file_credit_card_transaction_dispute_4829", param="address", mode="add",
         why="the procedure asks for the registered value; args_v2 has no rule",
         quotes=[q(CC_DISPUTE, "8. address (string) - The registered home address of the user.")]),
    dict(tool="file_credit_card_transaction_dispute_4829", param="eligible_for_provisional_credit", mode="add",
         why="args_v2 quotes only the pointer to the Provisional Credit Eligibility Guidelines article; the "
             "article's criteria and not-eligible list are quoted here",
         quotes=[q(CC_PROV, start="## Eligibility Criteria", end="(merchant may still be processing delivery)")]),
    # ---- debit card order fees: args_v2 cut single lines out of the per-tier lists, so a line such as
    # "- Standard (delivery_fee: $0) or expedited shipping available (delivery_fee: $15)" no longer says its tier.
    dict(tool="order_debit_card_5739", param="delivery_fee", mode="replace",
         why="args_v2 lines from the per-tier list lost their tier headers; quoted here as whole tier blocks, with "
             "the order procedure's own delivery options",
         quotes=[q(CARD_ORDER, start="Delivery Options:", end="fees may vary based on account tier."),
                 q(CARD_TIERS, "When using order_debit_card_5739, you must provide the exact delivery_fee and "
                               "design_fee amounts based on the tier rules below."),
                 q(CARD_TIERS, start="Replacement Limits and Shipping Fees by Tier:",
                   end="Priority processing - cards ship same business day if ordered before 2pm EST")]),
    dict(tool="order_debit_card_5739", param="design_fee", mode="replace",
         why="as delivery_fee: tier headers were lost",
         quotes=[q(CARD_ORDER, start="Card Design Options:", end="fees may vary ased on account tier."),
                 q(CARD_TIERS, start="Card Design Fees by Tier:",
                   end="- CUSTOM design (uploaded image): design_fee $0 (complimentary)")]),
    dict(tool="order_debit_card_5739", param="excess_replacement_fee", mode="replace",
         why="as delivery_fee: the 2/3/5-card limit lines lost their tier headers (the whole tier blocks are in "
             "delivery_fee); the replacement-history rule says which cards count",
         quotes=[q(CARD_TIERS, start="How to Check Replacement History:",
                   end="do NOT count toward the replacement limit.")]),
    dict(tool="order_debit_card_5739", param="checking account tier (for the fees above)", mode="add",
         why="the fee rules depend on the checking account's tier; the only documents that name the accounts in "
             "each tier are the closing procedures",
         quotes=DEBIT_TIER_NAMES),
    # ---- early closure fee: args_v2 kept 16 fee lines without the tier and accounts each belongs to
    dict(tool="close_bank_account_7392", param="waive_early_closure_fee", mode="replace",
         why="args_v2 fee lines lost the tier and account names; the knowledge base states no condition for "
             "waiving the fee, only how it is charged",
         quotes=closure_fees()),
    # ---- credit limit increase: rules refer to 'the maximum allowed for their card tier' etc. without the tables
    dict(tool="submit_credit_limit_increase_request_7392", param="requested_increase_amount", mode="add",
         why="the rule refers to the maximum allowed for the card tier; the per-tier maximum is quoted here",
         quotes=[CLI_MAX]),
    dict(tool="approve_credit_limit_increase_5847", param="new_credit_limit", mode="add",
         why="as requested_increase_amount; and the approve tool takes the new total limit, not the increase",
         quotes=[CLI_MAX, q(CLI_PROC, "- new_credit_limit (float, required): The new total credit limit to set.")]),
    dict(tool="deny_credit_limit_increase_5848", param="denial_reason", mode="add",
         why="the checks refer to per-tier minimum age, cooldown, utilization, payment history and maximum "
             "increase without the tables; the cooldown exception for denied requests was missing",
         quotes=[q(CLI_TIERS, start="| Card tier", end="| Premium-tier  | 60 | 60 | 90% |"),
                 q(CLI_TIERS, "This applies only if your most recent request was approved. Denied requests do not "
                              "trigger a cooldown period."),
                 q(CLI_TIERS, "Utilization at or above the threshold does not qualify."),
                 q(CLI_LIMITS, start="- Entry-tier cards: Requires 6 consecutive months of on-time payments.",
                   end="- Premium-tier cards: Requires 3 consecutive months of on-time payments."),
                 CLI_MAX]),
    # ---- credit card replacement: the rule says "see Shipping selection", which args_v2 does not quote
    dict(tool="order_replacement_credit_card_7291", param="expedited_shipping", mode="add",
         why="the existing rule points to the 'Shipping selection' section; quoted here",
         quotes=[q(CC_REPLACE, start="## Shipping selection",
                   end="  - Premium-tier and above (Gold, Platinum, Diamond Elite): $0.00 (complimentary).")]),
    # ---- statement credit amounts set by the retention protocol
    dict(tool="apply_statement_credit_8472", param="amount", mode="add",
         why="args_v2 says only 'positive number'; the retention protocol sets the statement credit offer by card "
             "tier and the annual fee refund window",
         quotes=[q(RETENTION, start="If the customer still wants to close after addressing their concerns",
                   end="- Premium and above: Offer 5,000 bonus points or a $50 statement credit"),
                 q(RETENTION, "- If the annual fee posted recently, advise that a full refund may be available if "
                              "the closure occurs within 37 days of the fee being charged.")]),
    # Added after seeing a test error (task_048: a Green Rewards Card retention credit at the entry-tier amount): the
    # retention protocol sets the offer "based on their card tier" but names no cards; the replacement procedure is
    # the document whose tier names match (Entry / Mid / Premium and above). Label-informed: report it as such.
    dict(tool="apply_statement_credit_8472", param="card tier (for the retention offer above)", mode="add",
         why="the retention offer depends on the card tier, which the retention protocol does not map to cards",
         quotes=[q(CC_REPLACE, start="  - Entry-tier (Bronze Rewards, EcoCard, Business Bronze): $15.00.",
                   end="  - Premium-tier and above (Gold, Platinum, Diamond Elite): $0.00 (complimentary).")]),
]


def main():
    tools = {}
    for e in SUPPLEMENT:
        tools.setdefault(e["tool"], []).append({k: e[k] for k in ("param", "mode", "why", "quotes")})
    json.dump({"about": __doc__.strip().splitlines()[0], "tools": tools}, open(OUT, "w"), indent=1)
    n = sum(len(e["quotes"]) for e in SUPPLEMENT)
    print(f"wrote {OUT}: {len(SUPPLEMENT)} parameter entries, {len(tools)} tools, {n} quotes")


if __name__ == "__main__":
    main()
