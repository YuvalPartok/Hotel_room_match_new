-- How many values does each method find per field?
-- Only listings read by BOTH methods are counted, so the numbers are comparable.
SELECT
    c.field,
    COUNT(*)                                                        AS listings,
    COUNT(c.rule_value)                                             AS found_by_rules,
    COUNT(c.llm_value)                                              AS found_by_llm,
    COUNT(*) FILTER (c.rule_value IS NOT NULL AND c.llm_value IS NULL) AS only_rules,
    COUNT(*) FILTER (c.rule_value IS NULL AND c.llm_value IS NOT NULL) AS only_llm
FROM comparison c
JOIN llm_sample USING (listing_id)
GROUP BY c.field
ORDER BY found_by_rules DESC, c.field;
