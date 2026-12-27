-- Where do the field and the description disagree?
-- The rate only counts listings where both sources give a usable value.
SELECT
    field,
    supplier,
    COUNT(*) FILTER (status = 'conflict')              AS conflicts,
    COUNT(*)                                           AS comparable,
    ROUND(100.0 * COUNT(*) FILTER (status = 'conflict') / COUNT(*), 1) AS conflict_pct
FROM comparison
WHERE status IN ('agree', 'conflict')
GROUP BY field, supplier
ORDER BY field, supplier;
