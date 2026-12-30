const express = require("express");

const router = express.Router();

router.get("/", (req, res) => {
  res.json({
    application: "SoilAdvisor",
    status: "Running"
  });
});

module.exports = router;