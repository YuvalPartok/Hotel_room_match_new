-- Shared views used by every query. Raw data is never modified.

-- One comparable scale for sizes (sqm) and prices (USD).
-- A size without a unit cannot be converted, so room_size_sqm stays NULL.
CREATE OR REPLACE VIEW listings_std AS
SELECT
    l.*,
    l.room_size * u.to_sqm                                      AS room_size_sqm,
    l.price * c.usd_per_unit                                    AS price_usd,
    l.room_size IS NOT NULL AND l.room_size_unit IS NULL        AS size_unit_unknown
FROM listings l
LEFT JOIN unit_factors   u ON l.room_size_unit = u.unit
LEFT JOIN currency_rates c ON l.currency = c.currency;

-- One row per value outside its valid range (ranges come from src/config.py).
CREATE OR REPLACE VIEW impossible_values AS
WITH numeric_values AS (
    -- UNPIVOT drops NULLs, so missing values are not counted as impossible.
    UNPIVOT (
        SELECT listing_id, supplier, room_size_sqm,
               num_beds::DOUBLE AS num_beds, rating, price_usd
        FROM listings_std
    )
    ON room_size_sqm, num_beds, rating, price_usd
    INTO NAME field VALUE value
)
SELECT
    n.listing_id, n.supplier, n.field, n.value,
    CASE WHEN n.value < r.min_value THEN 'too low' ELSE 'too high' END AS problem
FROM numeric_values n
JOIN valid_ranges r USING (field)
WHERE n.value < r.min_value OR n.value > r.max_value;
