-- Average like-for-like price difference for every pair of suppliers.
SELECT
    supplier_1,
    supplier_2,
    COUNT(*)                                  AS comparisons,
    ROUND(AVG(price_gap_usd), 2)              AS mean_gap_usd,
    ROUND(100 * AVG(price_gap_share), 1)      AS mean_gap_pct
FROM price_gaps
GROUP BY supplier_1, supplier_2
ORDER BY mean_gap_usd DESC;
