"""Table schemas: column name -> (DuckDB type, meaning)."""

LISTINGS = {
    "listing_id": ("VARCHAR", "Unique ID of the supplier listing"),
    "supplier": ("VARCHAR", "Supplier that published the listing"),
    "hotel_id": ("VARCHAR", "Hotel ID, shared by all suppliers"),
    "hotel_name": ("VARCHAR", "Hotel name"),
    "city": ("VARCHAR", "City"),
    "country": ("VARCHAR", "Country"),
    "room_type": ("VARCHAR", "Room type in the supplier's wording"),
    "room_size": ("DOUBLE", "Room size, in the unit given by room_size_unit"),
    "room_size_unit": ("VARCHAR", "Raw unit label; can be missing"),
    "num_beds": ("INTEGER", "Number of beds"),
    "bed_size": ("VARCHAR", "Bed size in the supplier's wording"),
    "view": ("VARCHAR", "View in the supplier's wording"),
    "meals": ("VARCHAR", "Meal plan in the supplier's wording"),
    "refundable": ("VARCHAR", "Refund rule in the supplier's wording"),
    "rating": ("DOUBLE", "Guest rating shown by the supplier, 0-10"),
    "price": ("DOUBLE", "Price per night in the listing currency"),
    "currency": ("VARCHAR", "Currency of the price"),
    "description": ("VARCHAR", "Free text"),
}

CANONICAL_ROOMS = {
    "canonical_room_id": ("VARCHAR", "Ground-truth room ID, never a model feature"),
    "hotel_id": ("VARCHAR", "Hotel ID"),
    "hotel_name": ("VARCHAR", "Hotel name"),
    "city": ("VARCHAR", "City"),
    "country": ("VARCHAR", "Country"),
    "stars": ("INTEGER", "Hotel star level, 3-5"),
    "room_type": ("VARCHAR", "True room type"),
    "room_size_sqm": ("DOUBLE", "True size in square meters"),
    "num_beds": ("INTEGER", "True number of beds"),
    "bed_size": ("VARCHAR", "True bed size"),
    "view": ("VARCHAR", "True view"),
    "meals": ("VARCHAR", "Default meal plan"),
    "refundable": ("VARCHAR", "Default refund rule"),
    "rating": ("DOUBLE", "True rating, before supplier bias"),
    "base_price_usd": ("DOUBLE", "Price for room only, non-refundable, in USD"),
}

# Attributes that can appear in a description, with their standard values.
# None means the attribute is a number (sizes always in square meters).
ATTRIBUTES = {
    "room_type": ["Standard", "Superior", "Deluxe", "Executive", "Family", "Studio",
                  "Junior Suite", "Suite"],
    "room_size": None,
    "num_beds": None,
    "bed_size": ["Twin", "Double", "Queen", "King"],
    "view": ["Sea", "City", "Garden", "Pool", "Mountain", "Courtyard"],
    "meals": ["Room only", "Breakfast", "Half board", "Full board", "All inclusive"],
    "refundable": ["Refundable", "Non-refundable"],
    "rating": None,
}
