-- How often is each structured field empty, per supplier?
WITH long AS (
    SELECT supplier, field, value
    FROM (
        -- UNPIVOT needs a single type, so every column is cast to text.
        SELECT supplier, room_type, room_size::VARCHAR AS room_size,
               num_beds::VARCHAR AS num_beds, bed_size, "view", meals, refundable,
               rating::VARCHAR AS rating, price::VARCHAR AS price
        FROM listings
    )
    UNPIVOT INCLUDE NULLS (
        value FOR field IN (room_type, room_size, num_beds, bed_size, "view",
                            meals, refundable, rating, price)
    )
)
SELECT
    field,
    supplier,
    COUNT(*)                                            AS listings,
    COUNT(*) - COUNT(value)                             AS missing,
    ROUND(100.0 * (COUNT(*) - COUNT(value)) / COUNT(*), 1) AS missing_pct
FROM long
GROUP BY field, supplier
ORDER BY field, supplier;
