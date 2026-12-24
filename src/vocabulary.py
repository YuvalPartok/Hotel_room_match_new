"""How each supplier style words the same canonical value."""

# attribute -> canonical value -> style -> possible wordings
VOCABULARY = {
    "room_type": {
        "Standard": {"full": ["Standard Room"], "abbr": ["STD", "STD RM"],
                     "casual": ["Classic Room", "Std. Room"]},
        "Superior": {"full": ["Superior Room"], "abbr": ["SUP", "SUP RM"],
                     "casual": ["Superior", "Room - Superior"]},
        "Deluxe": {"full": ["Deluxe Room"], "abbr": ["DLX", "DLX RM"],
                   "casual": ["De Luxe Room", "Room, Deluxe"]},
        "Executive": {"full": ["Executive Room"], "abbr": ["EXEC", "EXEC RM"],
                      "casual": ["Business Room", "Exec. Room"]},
        "Family": {"full": ["Family Room"], "abbr": ["FAM", "FAM RM"],
                   "casual": ["Family", "Room for Families"]},
        "Studio": {"full": ["Studio"], "abbr": ["STU", "STUDIO"],
                   "casual": ["Studio Apartment", "Studio w/ Kitchenette"]},
        "Junior Suite": {"full": ["Junior Suite"], "abbr": ["JR STE", "JS"],
                         "casual": ["Jr. Suite", "Mini Suite"]},
        "Suite": {"full": ["Suite", "One Bedroom Suite"], "abbr": ["STE", "1BR STE"],
                  "casual": ["Suite w/ Living Room", "Full Suite"]},
    },
    "bed_size": {
        "Twin": {"full": ["Twin"], "abbr": ["TWN", "TW"], "casual": ["Single", "Twin"]},
        "Double": {"full": ["Double"], "abbr": ["DBL"], "casual": ["Full", "Double"]},
        "Queen": {"full": ["Queen"], "abbr": ["QN", "Q"], "casual": ["Queen", "Queen-size"]},
        "King": {"full": ["King"], "abbr": ["KG", "K"], "casual": ["King", "King-size"]},
    },
    "view": {
        "Sea": {"full": ["Sea View"], "abbr": ["SV", "SEA VW"],
                "casual": ["Ocean View", "Overlooking the Sea"]},
        "City": {"full": ["City View"], "abbr": ["CV", "CTY VW"],
                 "casual": ["Urban View", "Overlooking the City"]},
        "Garden": {"full": ["Garden View"], "abbr": ["GV", "GDN VW"],
                   "casual": ["Overlooking the Garden", "Gardens View"]},
        "Pool": {"full": ["Pool View"], "abbr": ["PV", "POOL VW"],
                 "casual": ["Poolside", "Overlooking the Pool"]},
        "Mountain": {"full": ["Mountain View"], "abbr": ["MV", "MTN VW"],
                     "casual": ["Hills View", "Overlooking the Mountains"]},
        "Courtyard": {"full": ["Courtyard View"], "abbr": ["CYV", "CTYD VW"],
                      "casual": ["Inner Courtyard", "Patio View"]},
    },
    "meals": {
        "Room only": {"full": ["Room only"], "abbr": ["RO"],
                      "casual": ["No meals", "Meals not included"]},
        "Breakfast": {"full": ["Breakfast included"], "abbr": ["BB", "B&B"],
                      "casual": ["Free breakfast", "With breakfast"]},
        "Half board": {"full": ["Half board"], "abbr": ["HB"],
                       "casual": ["Breakfast and dinner", "Half-board"]},
        "Full board": {"full": ["Full board"], "abbr": ["FB"],
                       "casual": ["Three meals a day", "Full-board"]},
        "All inclusive": {"full": ["All inclusive"], "abbr": ["AI", "ALL INCL"],
                          "casual": ["All-inclusive", "Food and drinks included"]},
    },
    "refundable": {
        "Refundable": {"full": ["Refundable"], "abbr": ["RF", "REF"],
                       "casual": ["Free cancellation", "Fully refundable"]},
        "Non-refundable": {"full": ["Non-refundable"], "abbr": ["NRF", "NON-REF"],
                           "casual": ["No refund", "Cannot be cancelled"]},
    },
}

# Text that carries no matching information.
FILLER = {
    "full": ["The room offers free Wi-Fi and air conditioning.",
             "Guests can enjoy a private bathroom and a flat-screen TV.",
             "A comfortable choice for leisure and business travellers.",
             "Daily housekeeping is provided."],
    "abbr": ["WIFI", "A/C", "TV", "PVT BATH", "SAFE", "MINIBAR"],
    "casual": ["great for a weekend away", "free wifi", "comfy and quiet",
               "nice bathroom with shower", "close to everything"],
}
